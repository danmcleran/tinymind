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

Whole-model code generation and static activation memory planning for the
records tinymind_import_onnx parses.

The weights header the importer writes holds every constant a layer needs, but
leaves the wiring to the caller: which layer type each record becomes, which
buffer it reads, and where its output lives. This module writes that wiring as
a second header, model.hpp, holding

  * one constexpr layer object per record (QConv2D, QConv2DPerChannel, and
    QPointwiseConv2D / QPointwiseConv2DPerChannel for an unpadded 1x1
    stride-1 convolution, QDepthwiseConv2D, QDense, QMaxPool2D, QAdd,
    QSoftmaxFixedPoint1D, and for
    the TFLite importer's records QAvgPool2D / QGlobalAvgPool2D and TFLM's
    integer mean, a window sum through one Requantizer) with
    its weights, biases and requantizers bound at compile time, so the object
    sits in flash and the compiler folds its fields into the kernels;
  * the 256-entry lookup tables for Sigmoid and Tanh records (HardSigmoid,
    HardSwish, Gelu and Elu records carry the importer's table) and the QAdd and
    softmax parameters, computed here rather than by the host-only builders in
    qcalibration.hpp / qactivations.hpp, so the generated model compiles with
    TINYMIND_ENABLE_FLOAT=0 and TINYMIND_ENABLE_STD=0;
  * a memory plan: every intermediate activation gets a fixed offset into one
    caller-owned arena, and two activations share bytes when no layer needs
    both at once (see plan_memory);
  * forward(input, output, arena), which runs the layers in graph order,
    with an overload that calls a hook around every layer (to time layers or
    trace activations), and forwardLayer(), which runs one layer at a time;
  * or, with streaming=True, step(frame, output, state, arena), which runs a
    model over a window of frames one new frame at a time and keeps each
    layer's last frames in a caller-owned state (see plan_stream).

The model input and output are caller-owned and are not part of the arena: the
first layers read `input` directly and the last layer writes `output`. The
arena must not overlap either of them.

Everything computed here mirrors a C++ host builder, and the tests compare
the two: quantize_multiplier mirrors quantizeMultiplier, qadd_params
mirrors buildQAddParams, softmax_params mirrors
buildQSoftmaxFixedPointParams and activation_lut mirrors buildQSigmoidLUT /
buildQTanhLUT.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import tinymind_import_onnx as ti


# ----------------------------------------------------------------------------
# Static memory planning.
# ----------------------------------------------------------------------------


@dataclass
class PlannedBuffer:
    """One arena region. `layers` lists the records whose output lives in it:
    more than one when an element-wise layer writes over its input."""

    size: int
    first: int
    last: int
    layers: list = field(default_factory=list)
    offset: int = -1


@dataclass
class MemoryPlan:
    buffers: list
    offsets: dict            # layer index -> arena offset of its output
    arena_size: int          # bytes the planned arena needs
    unshared_size: int       # bytes if every output had its own buffer
    lower_bound: int         # bytes live at the busiest layer (an overlapped pair at its least); no plan beats it
    alignment: int


def _align(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


# Records whose kernel reads element j before it writes element j and touches
# no other element, so the output may overwrite an input of the same size.
IN_PLACE_OPS = ("Relu", "Sigmoid", "Tanh", "HardSwish", "HardSigmoid", "Gelu", "Add", "Mul", "Sub", "Maximum",
                "Minimum", "LeakyRelu", "Elu", "PRelu", "Lookup")

# Element-wise activations a 256-entry int8 table computes (layer.lut).
LUT_OPS = ("Sigmoid", "Tanh", "HardSwish", "HardSigmoid", "Gelu", "LeakyRelu", "Elu", "Lookup")


def _place_first_fit(buffers) -> None:
    """TFLite Micro's greedy-by-size: the largest buffer first, each at the
    lowest aligned offset that overlaps no buffer it is live beside."""
    placed: list[PlannedBuffer] = []
    for buf in sorted(buffers, key=lambda b: (-b.size, b.first)):
        clashes = sorted((p for p in placed if p.first <= buf.last and buf.first <= p.last),
                         key=lambda p: p.offset)
        offset = 0
        for p in clashes:
            if offset + buf.size <= p.offset:
                break
            offset = max(offset, p.offset + p.size)
        buf.offset = offset
        placed.append(buf)


def _place_overlapping(buffers, below: dict) -> None:
    """Greedy-by-size placement where some pairs may share bytes.

    below maps id(buffer) to [(source buffer, d)]: the buffer holds a layer's
    output that may lie over that source, its input, as long as it starts at
    least d bytes below it (cpp/qoverlap.hpp); the two are live together only
    during that layer. Offsets may go negative while placing, since an output
    goes below its input, and are shifted to start at 0 at the end. Each
    buffer takes the candidate offset that keeps the arena's extent smallest.
    """
    above: dict = {}
    for b in buffers:
        for src, d in below.get(id(b), ()):
            above.setdefault(id(src), []).append((b, d))
    placed: list[PlannedBuffer] = []
    placed_ids: set = set()
    lo, hi = 0, 0
    for buf in sorted(buffers, key=lambda b: (-b.size, b.first)):
        clashes = [p for p in placed if p.first <= buf.last and buf.first <= p.last]
        under = {id(q): d for q, d in below.get(id(buf), ()) if id(q) in placed_ids}
        over = {id(q): d for q, d in above.get(id(buf), ()) if id(q) in placed_ids}

        def fits(x: int) -> bool:
            for p in clashes:
                if x + buf.size <= p.offset or p.offset + p.size <= x:
                    continue
                if id(p) in under and x <= p.offset - under[id(p)]:
                    continue
                if id(p) in over and x >= p.offset + over[id(p)]:
                    continue
                return False
            return True

        candidates = {0}
        for p in clashes:
            candidates.add(p.offset + p.size)
            candidates.add(p.offset - buf.size)
            if id(p) in under:
                candidates.add(p.offset - under[id(p)])
            if id(p) in over:
                candidates.add(p.offset + over[id(p)])
        best = None
        for x in sorted(candidates, key=lambda c: (max(hi, c + buf.size) - min(lo, c) if placed
                                                   else buf.size, abs(c), c)):
            if fits(x):
                best = x
                break
        buf.offset = best
        lo = min(lo, best) if placed else best
        hi = max(hi, best + buf.size) if placed else best + buf.size
        placed.append(buf)
        placed_ids.add(id(buf))
    for b in buffers:
        b.offset -= lo


def overlap_displacement(layer, elem: int, band_rows: Optional[int] = None) -> Optional[int]:
    """The bytes a layer's output must start below its input to overlap it
    (QOverlap<Layer>::displacement() in cpp/qoverlap.hpp), or None for a
    layer whose kernel rereads its whole input (depthwise, pointwise, global
    pooling, dilated or grouped convolutions). The caller excludes int4 and
    palettized convolutions.

    band_rows: the displacement of a depthwise or pointwise layer run in
    bands of that many output rows (QBanded in cpp/qbanded.hpp), or None for
    a layer with fewer output rows than that or of another kind; the other
    layers then give None."""
    op = layer.op_type
    g = layer.geometry or {}
    if band_rows is not None:
        if op == "Conv" and _is_pointwise(layer):
            out_c = g["NumFilters"]
        elif op in ("DepthwiseConv", "AveragePool") and not _is_general_conv(layer):
            out_c = g["InputChannels"]
        else:
            return None
    elif op == "Conv":
        if _is_general_conv(layer) or _is_pointwise(layer):
            return None
        out_c = g["NumFilters"]
    elif op == "MaxPool":
        out_c = g["InputChannels"]
    elif op == "AvgPool2D":
        if g["KernelHeight"] == g["InputHeight"] and g["KernelWidth"] == g["InputWidth"] and not _pool_pads(g):
            return None
        out_c = g["InputChannels"]
    else:
        return None
    h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
    pad_top = g.get("PadTop", 0)
    out_h = (h + pad_top + g.get("PadBottom", 0) - g["KernelHeight"]) // g["StrideH"] + 1
    out_w = (w + g.get("PadLeft", 0) + g.get("PadRight", 0) - g["KernelWidth"]) // g["StrideW"] + 1
    row_in, row_out = w * c * elem, out_w * out_c * elem
    band = 1 if band_rows is None else band_rows
    if band_rows is not None and band >= out_h:
        return None   # one band is the whole layer: nothing to band
    worst = 0
    for r in range((out_h + band - 1) // band):
        dead = min(h, max(0, r * band * g["StrideH"] - pad_top))
        worst = max(worst, min(out_h, (r + 1) * band) * row_out - dead * row_in)
    return worst


ROW_STREAM_OPS = ("Conv", "DepthwiseConv", "AveragePool", "MaxPool", "AvgPool2D")


def row_stream_window_rows(layer) -> int:
    """The most input rows one output row of a convolution or pool reads
    (QRowBandRun<Layer, 1>::windowRows() in cpp/qrowband.hpp): the rows of
    its input a row-streamed stage keeps."""
    g = layer.geometry
    h, kh, sh, pt = g["InputHeight"], g["KernelHeight"], g["StrideH"], g.get("PadTop", 0)
    oh = (h + pt + g.get("PadBottom", 0) - kh) // sh + 1
    return max(min(h, r * sh - pt + kh) - max(0, r * sh - pt) for r in range(oh))


def row_stream_prefix(layers, excluded=frozenset()) -> int:
    """How many leading layers may run as one row-streamed stage: a chain
    from the model's input of convolutions, depthwise layers and pools, each
    output read by the next layer only and as the same map (a reshape
    between them leaves the values but not the rows), ending before the last
    layer. excluded: layers whose generated form QRowBandRun does not take (int4 or
    palettized weights)."""
    readers: dict = {}
    for i, layer in enumerate(layers):
        for j in layer.sources:
            readers.setdefault(j, []).append(i)
    n = 0
    for i, layer in enumerate(layers[:-1]):
        if layer.op_type not in ROW_STREAM_OPS or i in excluded or _is_general_conv(layer):
            break
        if list(layer.sources) != [i - 1] or (i > 0 and readers.get(i - 1) != [i]):
            break
        g = layer.geometry
        if i > 0 and (g["InputHeight"], g["InputWidth"], g["InputChannels"]) != written:
            break
        written = (g["OutputHeight"], g["OutputWidth"], g.get("NumFilters", g["InputChannels"]))
        n = i + 1
    return n


def plan_row_stream(layers, sizes: dict, stage: int, elem: int = 1) -> tuple:
    """The arena a row-streamed stage of the first `stage` layers needs:
    (sizes, live_until) for plan_memory. Each output inside the stage lives
    in a window of the rows its reader reads at once, for the whole stage
    (the layers run interleaved, one row at a time); the stage's last output
    exists in full."""
    planned = dict(sizes)
    live = {}
    for j in range(stage - 1):
        g = layers[j + 1].geometry
        planned[j] = row_stream_window_rows(layers[j + 1]) * g["InputWidth"] * g["InputChannels"] * elem
        live[j] = stage - 1
    return planned, live


def plan_memory(layers, sizes: dict, alignment: int = 4, in_place: bool = True,
                skip: frozenset = frozenset(), last_scratch: int = 0, keep: frozenset = frozenset(),
                overlap: Optional[dict] = None, live_until: Optional[dict] = None) -> MemoryPlan:
    """Give every intermediate output an offset into one arena.

    A layer's output is live from the layer that writes it to the last layer
    that reads it, both included, so a layer's inputs and output never share
    bytes unless the layer is element-wise and its input dies there (then the
    output takes over the input's buffer, which IN_PLACE_OPS lists). The last
    record writes the caller's output buffer and is not planned, and neither
    are the records in skip (a streaming model keeps their outputs in its
    state, see plan_stream). last_scratch, when not 0, plans that many bytes
    of scratch for the last record, live during it only (a detection
    post-processing step's working memory, which may reuse dead activations).
    The outputs in keep stay live to the end of the model (a trainable
    model's backward() reads them after forward() returns). live_until maps
    an output to a layer it stays live to at least (the windows of a
    row-streamed stage, live until the stage ends; see plan_row_stream).

    Placement is TFLite Micro's greedy-by-size: the largest buffer first,
    each at the lowest aligned offset that overlaps no buffer it is live
    beside. The result is never above the unshared total and is usually at
    or near lower_bound, the bytes live during the busiest layer.

    overlap maps a layer index to the bytes its output must start below its
    input to share bytes with it (overlap_displacement). When that input dies
    at the layer, the pair may overlap; the planner then also places with
    overlaps allowed and keeps whichever arena is smaller, so a model never
    gets a larger arena than without them. lower_bound counts the bytes an
    overlapped pair needs at the least, max(output, displacement + input).
    """
    n = len(layers)
    last_use = {i: i for i in range(n)}
    for i, layer in enumerate(layers):
        for j in layer.sources:
            if j >= 0:
                last_use[j] = max(last_use[j], i)
    for j in keep:
        if 0 <= j < n:
            last_use[j] = n - 1
    for j, t in (live_until or {}).items():
        if 0 <= j < n:
            last_use[j] = max(last_use[j], t)

    owner: dict[int, PlannedBuffer] = {}
    buffers: list[PlannedBuffer] = []
    for i, layer in enumerate(layers[:-1]):
        if i in skip:
            continue
        target = None
        if in_place and layer.op_type in IN_PLACE_OPS:
            for j in layer.sources:
                if j < 0 or j not in owner:
                    continue
                buf = owner[j]
                if buf.last == i and sizes[j] == sizes[i]:
                    target = buf
                    break
        if target is None:
            target = PlannedBuffer(size=_align(sizes[i], alignment), first=i, last=last_use[i])
            buffers.append(target)
        else:
            target.last = last_use[i]
        target.layers.append(i)
        owner[i] = target
    if last_scratch:
        target = PlannedBuffer(size=_align(last_scratch, alignment), first=n - 1, last=n - 1)
        target.layers.append(n - 1)
        buffers.append(target)
        owner[n - 1] = target

    # Pairs that may overlap: a layer with a displacement whose one input is
    # an activation that dies with it.
    below: dict = {}
    saving = {}
    for i, d in (overlap or {}).items():
        if i not in owner or d is None:
            continue
        srcs = layers[i].sources
        if len(srcs) != 1 or srcs[0] < 0 or srcs[0] not in owner:
            continue
        out_buf, in_buf = owner[i], owner[srcs[0]]
        if in_buf.last != i or out_buf.first != i or out_buf is in_buf:
            continue
        d = _align(d, alignment)
        if d >= out_buf.size:
            continue  # the output would clear its input anyway: nothing to share
        below.setdefault(id(out_buf), []).append((in_buf, d))
        saving[i] = out_buf.size + in_buf.size - max(out_buf.size, d + in_buf.size)

    _place_first_fit(buffers)
    arena = max((b.offset + b.size for b in buffers), default=0)
    if below and any(v > 0 for v in saving.values()):
        first_fit = [b.offset for b in buffers]
        for b in buffers:
            b.offset = None
        _place_overlapping(buffers, below)
        overlapped = max((b.offset + b.size for b in buffers), default=0)
        if overlapped < arena:
            arena = overlapped
        else:
            for b, x in zip(buffers, first_fit):
                b.offset = x
    lower = max((sum(b.size for b in buffers if b.first <= t <= b.last) - saving.get(t, 0) for t in range(n)),
                default=0)
    unshared = (sum(_align(sizes[i], alignment) for i in range(n - 1) if i not in skip)
                + (_align(last_scratch, alignment) if last_scratch else 0))
    offsets = {i: owner[i].offset for i in owner}
    return MemoryPlan(buffers=buffers, offsets=offsets, arena_size=arena,
                      unshared_size=unshared, lower_bound=lower, alignment=alignment)


def check_plan(plan: MemoryPlan, layers=None, overlap: Optional[dict] = None) -> None:
    """Raise AssertionError if two buffers that are live together overlap,
    other than a layer's output lying at least its displacement below its
    input (overlap, as given to plan_memory)."""
    allowed = {}
    for i, d in (overlap or {}).items():
        if d is None or layers is None or i not in plan.offsets or len(layers[i].sources) != 1:
            continue
        j = layers[i].sources[0]
        if j in plan.offsets:
            allowed[(i, j)] = _align(d, plan.alignment)
    owners = {}
    for b in plan.buffers:
        for i in b.layers:
            owners.setdefault(id(b), []).append(i)
    for a in plan.buffers:
        assert a.offset >= 0 and a.offset % plan.alignment == 0, a
        for b in plan.buffers:
            if a is b:
                continue
            live_together = a.first <= b.last and b.first <= a.last
            disjoint = a.offset + a.size <= b.offset or b.offset + b.size <= a.offset
            if not live_together or disjoint:
                continue
            # a holds an overlapped output and b its input.
            ok = any((i, j) in allowed and b.offset - a.offset >= allowed[(i, j)]
                     for i in owners.get(id(a), ()) for j in owners.get(id(b), ()))
            ok = ok or any((i, j) in allowed and a.offset - b.offset >= allowed[(i, j)]
                           for i in owners.get(id(b), ()) for j in owners.get(id(a), ()))
            assert ok, (a, b)


# ----------------------------------------------------------------------------
# Mirrors of the host-only C++ builders.
# ----------------------------------------------------------------------------


def _f32(x: float) -> float:
    """Round a double to the nearest float, as a C++ float variable holds it."""
    import numpy as np
    return float(np.float32(x))


def qadd_params(a_scale: float, b_scale: float, out_scale: float, left_shift: int = 20) -> dict:
    """Mirror qcalibration.hpp::buildQAddParams (float scales in)."""
    a, b, o = _f32(a_scale), _f32(b_scale), _f32(out_scale)
    twice_max = 2.0 * (a if a > b else b)
    real_out = twice_max / (float(1 << left_shift) * o)
    am, ash = ti.quantize_multiplier(a / twice_max)
    bm, bsh = ti.quantize_multiplier(b / twice_max)
    om, osh = ti.quantize_multiplier(real_out)
    return dict(left_shift=left_shift, input_a_multiplier=am, input_a_shift=ash,
                input_b_multiplier=bm, input_b_shift=bsh, output_multiplier=om, output_shift=osh)


def softmax_rows(layer) -> int:
    """The rows a Softmax record normalizes one by one (1 for a vector of
    class scores; H x W for a map's per-pixel scores, as FOMO's)."""
    return int((layer.geometry or {}).get("Rows", 1))


def fomo_decode(scores, grid_height: int, grid_width: int, classes: int, threshold: int,
                min_cells: int = 1, connect_diagonals: bool = False, max_detections: int = 10) -> list:
    """Mirror cpp/qfomo.hpp's QFomoDecoder::decode bit for bit: the int8
    per-cell class scores (NHWC, class 0 the background) to a list of
    (y, x, cells, class, score) detections, centroids in 1/256 cell,
    strongest first."""
    s = [int(v) for v in (scores.reshape(-1) if hasattr(scores, "reshape") else scores)]
    cells = grid_height * grid_width
    cls = []
    for cell in range(cells):
        row = s[cell * classes:(cell + 1) * classes]
        best = 1
        for c in range(2, classes):
            if row[c] > row[best]:
                best = c
        cls.append(best if row[best] >= threshold else 0)
    found = []
    for seed in range(cells):
        k = cls[seed]
        if k == 0:
            continue
        stack, cls[seed] = [seed], 0
        sum_w = sum_y = sum_x = plain_y = plain_x = n = 0
        best = -128
        while stack:
            cell = stack.pop()
            r, c = divmod(cell, grid_width)
            score = s[cell * classes + k]
            w = score + 128
            sum_w += w
            sum_y += w * (2 * r + 1)
            sum_x += w * (2 * c + 1)
            plain_y += 2 * r + 1
            plain_x += 2 * c + 1
            n += 1
            best = max(best, score)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr == 0 and dc == 0) or (not connect_diagonals and dr != 0 and dc != 0):
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_height and 0 <= nc < grid_width and cls[nr * grid_width + nc] == k:
                        cls[nr * grid_width + nc] = 0
                        stack.append(nr * grid_width + nc)
        if n < min_cells:
            continue
        if sum_w == 0:
            y, x = (plain_y * 128 + n // 2) // n, (plain_x * 128 + n // 2) // n
        else:
            y, x = (sum_y * 128 + sum_w // 2) // sum_w, (sum_x * 128 + sum_w // 2) // sum_w
        found.append((y, x, n, k, best))
    # Strongest first; equal scores keep the order the groups were found in.
    found.sort(key=lambda d: -d[4])
    return found[:max_detections]


RECONSTRUCTION_MULTIPLIER_MAX = 1 << 23


def reconstruction_multiplier(input_scale: float, output_scale: float) -> int:
    """Mirror qanomaly.hpp::buildQReconstructionError: the input's scale in
    output steps, Q20. Raises ValueError for a pair of scales it refuses."""
    s_in, s_out = _f32(input_scale), _f32(output_scale)
    if not (s_in > 0.0 and s_out > 0.0 and math.isfinite(s_in) and math.isfinite(s_out)):
        raise ValueError(f"the input and output scales must be positive and finite, not {s_in} and {s_out}")
    m = math.floor(1048576.0 * s_in / s_out + 0.5)
    if not 1 <= m <= RECONSTRUCTION_MULTIPLIER_MAX:
        raise ValueError(f"the input's scale is {s_in / s_out:g} times the output's; a reconstruction error "
                         "needs at least 2^-21 and at most 8 (the output cannot cover a wider input)")
    return int(m)


def reconstruction_scores(inputs, outputs, multiplier: int, input_zp: int, output_zp: int,
                          activation_bits: int = 8):
    """Mirror qanomaly.hpp's QReconstructionError bit for bit, one row per
    sample: (scores, squared errors). inputs and outputs are the quantized
    values on the model's two grids."""
    import numpy as np
    x = np.atleast_2d(np.asarray(inputs, dtype=np.int64))
    y = np.atleast_2d(np.asarray(outputs, dtype=np.int64))
    fraction, score_shift = (4, 8) if activation_bits == 8 else (0, 0)
    shift = 20 - fraction
    e = (((x - input_zp) * multiplier + (1 << (shift - 1))) >> shift) - ((y - output_zp) << fraction)
    sums = (e * e).sum(axis=1)
    count = x.shape[1]
    scores = [65535 if int(s) >= count << (32 - score_shift) else math.isqrt((int(s) << score_shift) // count)
              for s in sums]
    return np.array(scores, dtype=np.int64), sums


def _reconstruction_maps(layers) -> tuple:
    """The (height, width, channels) of the model's input and of its output,
    None where the records do not say (a vector, or a layer without them)."""
    first = next(l for l in layers if -1 in l.sources).geometry or {}
    in_map = (first["InputHeight"], first["InputWidth"], first["InputChannels"]) if "InputHeight" in first else None
    i = len(layers) - 1
    while i >= 0 and layers[i].op_type in LUT_OPS + ("Relu",):
        i = layers[i].sources[0]
    if i < 0:
        return in_map, in_map
    g = layers[i].geometry or {}
    if layers[i].op_type == "Pad":
        return in_map, _pad_output_shape(g)
    if "OutputHeight" in g:
        return in_map, (g["OutputHeight"], g["OutputWidth"], g.get("NumFilters", g.get("InputChannels")))
    return in_map, None


def softmax_params(input_scale: float, beta: float = 1.0, single: bool = False) -> tuple[int, int, int]:
    """Mirror qcalibration.hpp::buildQSoftmaxFixedPointParams for a float
    input scale; returns (input_multiplier, input_left_shift, diff_min).
    single: as it computes them with TINYMIND_SINGLE_ROUNDING=1. The two
    differ only at the cap, for beta * input_scale of 16 and up."""
    integer_bits = 5
    real = beta * _f32(input_scale) * float(1 << (31 - integer_bits))
    real = min(real, float((1 << (30 if single else 31)) - 1))
    mult, shift = ti.quantize_multiplier(real)
    left = -shift
    max_rescaled = float((1 << integer_bits) - 1) * float(1 << (31 - integer_bits)) / float(1 << left)
    return mult, left, -int(math.floor(max_rescaled))


def softmax16_params(input_scale: float, beta: float = 1.0) -> tuple[int, int]:
    """Mirror qsoftmax_fixedpoint.hpp::buildQSoftmaxInt16Params: the int16
    softmax's (input_multiplier, input_shift) for an int16 input of scale
    input_scale, as TFLite computes them (input_scale * beta / (10 / 65535)).
    input_shift has tinymind's sign (negative shifts left)."""
    return ti.quantize_multiplier(input_scale * beta / (10.0 / 65535.0))


SOFTMAX16_OUTPUT_SCALE = 1.0 / 32768.0


def per_rounding(double: str, single: str) -> str:
    """C++ for a constant that depends on how int32 rescaling rounds
    (TINYMIND_SINGLE_ROUNDING); the plain text where it does not."""
    if double == single:
        return double
    return f"#if TINYMIND_SINGLE_ROUNDING\n{single}#else\n{double}#endif\n"


def activation_lut(kind: str, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """Mirror qactivations.hpp::buildQSigmoidLUT / buildQTanhLUT: entry idx
    holds the output for the int8 input idx - 128. The builders compute in
    float; the products and quotients are rounded to float here in the same
    order, and exp / tanh are taken in double and rounded to float."""
    import numpy as np
    f = np.float32
    s_in, s_out, zp_out = f(in_scale), f(out_scale), f(out_zp)
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        if kind == "Sigmoid":
            e = f(math.exp(-float(x)))
            y = f(f(1.0) / f(f(1.0) + e))
        elif kind == "Tanh":
            y = f(math.tanh(float(x)))
        else:
            raise ValueError(kind)
        q = f(zp_out + f(y / s_out))
        lut.append(max(-128, min(127, ti.lround(float(q)))))
    return lut


def round_half_away(x: float) -> int:
    """std::round semantics on a double (ties away from zero), exactly."""
    return ti.lround(x)


def activation_lut16(kind: str, in_scale: float, in_zp: int, out_scale: float) -> list:
    """Mirror qactivations.hpp::buildQLUT16 (buildQSigmoidLUT16 /
    buildQTanhLUT16): 513 int16 entries, entry i the function at int16 input
    -32768 + 128 i less half the interval's midpoint interpolation error,
    on the symmetric output grid of out_scale. All in double, as there."""
    if kind == "Sigmoid":
        def fn(x):
            return 1.0 / (1.0 + math.exp(-x))
    elif kind == "Tanh":
        fn = math.tanh
    else:
        raise ValueError(kind)
    inv = 1.0 / out_scale
    lut = []
    for i in range(513):
        x = in_scale * float(-32768 + 128 * i - in_zp)
        sample = float(round_half_away(fn(x) * inv))
        v = sample
        if i < 512:
            x_next = in_scale * float(-32768 + 128 * (i + 1) - in_zp)
            mid_interp = float(round_half_away((fn(x_next) * inv + sample) / 2))
            mid = float(round_half_away(fn((x + x_next) / 2) * inv))
            v = sample - float(round_half_away((mid_interp - mid) / 2))
        lut.append(int(max(-32768.0, min(32767.0, v))))
    return lut


@dataclass
class Grid16:
    """An int8 activation grid widened to int16: symmetric (zero point 0)
    over the same real range, with the int8 range's ends as clamp bounds."""
    scale: float
    qmin: int
    qmax: int


def int16_grid(scale: float, zp: int) -> Grid16:
    """The int16 grid for an int8 tensor of (scale, zp). The int8 tensor
    holds reals in [lo, hi] = [(-128 - zp) * scale, (127 - zp) * scale]; the
    int16 grid is symmetric with scale max(|lo|, |hi|) / 32767, and a layer
    writing the tensor clamps to [lo, hi] on it. The clamp keeps whatever
    the int8 grid implied: a ReLU fused into the requantizer (zero point
    -128, so lo = 0) still clamps at zero."""
    lo = (-128 - zp) * scale
    hi = (127 - zp) * scale
    s16 = max(abs(lo), abs(hi)) / 32767.0
    return Grid16(scale=s16, qmin=max(-32768, round_half_away(lo / s16)),
                  qmax=min(32767, round_half_away(hi / s16)))


@dataclass
class Wide16x8:
    """A weight layer moved to int16 activations: int64 biases at the int16
    input scale, and one 64-bit requantizer per output channel."""
    biases: Optional[list]
    multipliers: list
    shifts: list
    qmin: int
    qmax: int


def requantize_16x8(layer) -> Wide16x8:
    """Move a weight record (Conv, DepthwiseConv, AveragePool, Dense) to
    int16 activations, keeping its int8 weights: the bias b (at input_scale *
    weight_scale) becomes round(b * input_scale / s_in16) at s_in16 *
    weight_scale, and each requantizer's ratio becomes s_in16 *
    weight_scale / s_out16. Raises ValueError for a ratio of 2^7 or more,
    beyond the 64-bit Requantizer's (TFLite's) shift contract."""
    gin = int16_grid(layer.input_scale, layer.input_zp)
    gout = int16_grid(layer.output_scale, layer.output_zp)
    multipliers, shifts = [], []
    for ws in layer.weight_scales:
        m, sh = ti.quantize_multiplier(gin.scale * float(ws) / gout.scale)
        if sh < -7:
            raise ValueError(f"{layer.name}: scale ratio {gin.scale * float(ws) / gout.scale:g} is 2^7 or more, "
                             "beyond the int64 requantizer's range")
        multipliers.append(m)
        shifts.append(sh)
    biases = None
    if layer.bias is not None:
        ratio = layer.input_scale / gin.scale
        biases = [round_half_away(float(b) * ratio) for b in layer.bias.tolist()]
    return Wide16x8(biases=biases, multipliers=multipliers, shifts=shifts, qmin=gout.qmin, qmax=gout.qmax)


def float_reference(layers, x):
    """Run parsed records in float: dequantized int8 weights and biases,
    real activations, every layer's output clipped to the real range its
    int8 grid holds, and no other rounding. Both the int8 and the 16x8 model
    approximate exactly this, so their distance from it measures what their
    activation grids cost. x is the model input (reals, flattened NHWC);
    returns the output, flattened. A softmax's output is not clipped: its
    int8 and int16 grids hold different ranges, and only the model's output
    may be a softmax."""
    import numpy as np
    vals = {-1: np.asarray(x, dtype=np.float64)}
    for i, l in enumerate(layers):
        g = l.geometry
        src = vals[l.sources[0]]
        op = l.op_type
        if l.weight is not None:
            out_ch = l.weight.shape[0]
            ws = np.array(l.weight_scales, dtype=np.float64)
            ws = np.repeat(ws, out_ch) if ws.size == 1 else ws
            w = l.weight.astype(np.float64) * ws.reshape((-1,) + (1,) * (l.weight.ndim - 1))
            b = np.zeros(out_ch) if l.bias is None else l.bias.astype(np.float64) * l.input_scale * ws
        if op == "Dense":
            y = w @ src + b
        elif op in ("Conv", "DepthwiseConv", "AveragePool", "MaxPool"):
            H, W, C = g["InputHeight"], g["InputWidth"], g["InputChannels"]
            KH, KW, SH, SW = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
            pads = ((g.get("PadTop", 0), g.get("PadBottom", 0)), (g.get("PadLeft", 0), g.get("PadRight", 0)), (0, 0))
            xp = np.pad(src.reshape(H, W, C), pads)
            OH, OW = g["OutputHeight"], g["OutputWidth"]
            y = np.zeros((OH, OW, g.get("NumFilters", C)))
            for oh in range(OH):
                for ow in range(OW):
                    patch = xp[oh * SH:oh * SH + KH, ow * SW:ow * SW + KW, :]
                    if op == "Conv":
                        y[oh, ow] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
                    elif op == "MaxPool":
                        y[oh, ow] = patch.max(axis=(0, 1))
                    else:
                        y[oh, ow] = np.einsum("hwc,chw->c", patch, w.reshape(C, KH, KW)) + b
        elif op == "Add":
            y = src + vals[l.sources[1]]
        elif op == "Relu":
            y = np.maximum(src, 0.0)
        elif op == "Sigmoid":
            y = 1.0 / (1.0 + np.exp(-src))
        elif op == "Tanh":
            y = np.tanh(src)
        elif op == "Softmax":
            rows = src.reshape(softmax_rows(l), -1)
            e = np.exp(rows - rows.max(axis=1, keepdims=True))
            vals[i] = (e / e.sum(axis=1, keepdims=True)).reshape(-1)
            continue
        else:
            raise ValueError(op)
        lo = (-128 - l.output_zp) * l.output_scale
        hi = (127 - l.output_zp) * l.output_scale
        vals[i] = np.clip(np.asarray(y, dtype=np.float64).reshape(-1), lo, hi)
    return vals[len(layers) - 1]


# ----------------------------------------------------------------------------
# Emitter.
# ----------------------------------------------------------------------------


SOFTMAX_OUTPUT_SCALE = 1.0 / 256.0
SOFTMAX_OUTPUT_ZERO_POINT = -128


def output_size(layer, sizes: dict) -> int:
    g = layer.geometry
    if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
        return g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
    if layer.op_type in ("MaxPool", "AvgPool2D"):
        return g["OutputHeight"] * g["OutputWidth"] * g["InputChannels"]
    if layer.op_type == "Mean":
        return g["InputChannels"]
    if layer.op_type == "Dense":
        return g["NumOutputs"]
    if layer.op_type == "Concat":
        return g["Pixels"] * g["OutputChannels"]
    if layer.op_type == "ConvTranspose":
        return g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
    if layer.op_type == "DetectionPostProcess":
        return 0        # writes the caller's QDetections, not an activation
    if layer.op_type == "Pad":
        return math.prod(_pad_output_shape(g))
    if layer.op_type in ("ReduceMax", "ArgMax"):
        return g["Outer"] * g["Inner"]
    if layer.op_type in RESIZE_OPS:
        return g["OutputHeight"] * g["OutputWidth"] * g["InputChannels"]
    if layer.op_type == "Slice":
        return g["Outer"] * g["Length"] * g["Inner"]
    if layer.op_type == "BatchMatMul":
        return g["Batches"] * g["M"] * g["N"]
    if layer.op_type == "LSTMSequence":
        return g["TimeSteps"] * g["NumHidden"]
    if layer.op_type == "SVDF":
        return g["NumUnits"]
    return sizes[layer.sources[0]]


def _pad_output_shape(g: dict) -> tuple:
    return (g["InputHeight"] + g["PadTop"] + g["PadBottom"], g["InputWidth"] + g["PadLeft"] + g["PadRight"],
            g["InputChannels"] + g["PadChannelFront"] + g["PadChannelBack"])


def _pad_typedef(g: dict, nm: str) -> str:
    return (f"typedef tinymind::QPad2D<int8_t, {g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, "
            f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, {g['PadChannelFront']}, "
            f"{g['PadChannelBack']}> {nm}_type;")


RESIZE_OPS = ("ResizeNearest", "ResizeBilinear")


def _f32(v: float) -> float:
    import struct
    return struct.unpack("<f", struct.pack("<f", v))[0]


def nearest_indices(in_size: int, out_size: int, align_corners: bool, half_pixel_centers: bool) -> list:
    """TFLite's GetNearestNeighbor for every output coordinate, evaluated in
    float32 as TFLite evaluates it. A float32 quotient or product rounded to
    the nearest float32 is the double one rounded once more, which is exact
    here: the double quotient of two small integers, and the product of two
    float32 values, are rounded only once to float32."""
    if align_corners and out_size > 1:
        scale = _f32(_f32(in_size - 1) / _f32(out_size - 1))
    else:
        scale = _f32(_f32(in_size) / _f32(out_size))
    offset = 0.5 if half_pixel_centers else 0.0
    out = []
    for x in range(out_size):
        v = _f32(_f32(x + offset) * scale)
        # TfLiteRound rounds half away from zero; v >= 0.
        index = min(math.floor(v + 0.5) if align_corners else math.floor(v), in_size - 1)
        out.append(max(0, index) if half_pixel_centers else index)
    return out


def _resize_decls(layer, nm: str) -> tuple:
    """The layer's typedef and the declarations it needs (a nearest resize's
    index tables), and its initializer, inside model_detail."""
    g = layer.geometry
    dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['OutputHeight']}, "
            f"{g['OutputWidth']}")
    if layer.op_type == "ResizeBilinear":
        flags = f"{'true' if g['AlignCorners'] else 'false'}, {'true' if g['HalfPixelCenters'] else 'false'}"
        return f"typedef tinymind::QResizeBilinear2D<int8_t, {dims}, {flags}> {nm}_type;", "", "{}"
    tables = []
    for axis, key, (i, o) in (("rows", "RowIndices", (g["InputHeight"], g["OutputHeight"])),
                              ("columns", "ColumnIndices", (g["InputWidth"], g["OutputWidth"]))):
        # An ONNX Resize carries its own tables (ONNX Runtime's coordinate
        # transformations and rounding modes); a TFLite one has TFLite's.
        idx = list(g[key]) if key in g else nearest_indices(i, o, g["AlignCorners"], g["HalfPixelCenters"])
        tables.append(f"        constexpr uint16_t {nm}_{axis}[{o}] = {{\n            "
                      + _rows(idx, 16, str) + "\n        };\n")
    return (f"typedef tinymind::QResizeNearest2D<int8_t, {dims}> {nm}_type;", "".join(tables),
            f"{{model_detail::{nm}_rows, model_detail::{nm}_columns}}")


def _layout_typedef(layer, nm: str) -> str:
    """A Slice's or a Transpose's typedef."""
    g = layer.geometry
    if layer.op_type == "Slice":
        return (f"typedef tinymind::QSlice<int8_t, {g['Outer']}, {g['AxisIn']}, {g['Inner']}, {g['Offset']}, "
                f"{g['Length']}> {nm}_type;")
    dims = ", ".join(str(g[f"D{k}"]) for k in range(4))
    perm = ", ".join(str(g[f"P{k}"]) for k in range(4))
    return f"typedef tinymind::QTranspose<int8_t, {dims}, {perm}> {nm}_type;"


def _batch_matmul_typedef(g: dict, nm: str) -> str:
    flags = ", ".join("true" if g[k] else "false" for k in ("AdjX", "AdjY", "LhsBroadcast", "RhsBroadcast"))
    return (f"typedef tinymind::QBatchMatMul<int8_t, {g['Batches']}, {g['M']}, {g['K']}, {g['N']}, {flags}> "
            f"{nm}_type;")


def _lstm_typedef(g: dict, nm: str) -> str:
    return (f"typedef tinymind::QLSTMSequence<int8_t, {g['NumInputs']}, {g['NumHidden']}, {g['TimeSteps']}> "
            f"{nm}_type;")


def _lstm_init(layer, weights: str, recurrent: str, biases: str, scalar) -> str:
    """QLSTMSequence's aggregate initializer; scalar(key, k) spells
    geometry[key][k] (k None for a scalar) as the generated code reads it."""
    def arr(key):
        return "{" + ", ".join(scalar(key, k) for k in range(4)) + "}"
    ones = ", ".join(scalar(k, None) for k in ("ForgetCellMultiplier", "ForgetCellShift", "InputCellMultiplier",
                                               "InputCellShift", "CellTanhMultiplier", "CellTanhShift"))
    return (f"{{{weights}, {recurrent}, {biases}, {scalar('InputZeroPoint', None)}, "
            f"{scalar('HiddenZeroPoint', None)}, {arr('InputMultipliers')}, {arr('InputShifts')}, "
            f"{arr('RecurrentMultipliers')}, {arr('RecurrentShifts')}, {ones}, {scalar('OutputMultiplier', None)}, "
            f"{scalar('OutputShift', None)}, {scalar('CellClip', None)}}}")


def _lstm_values(layer) -> dict:
    """Every QLSTMSequence parameter by name: the geometry's, the zero points
    and the output rescale."""
    v = dict(layer.geometry)
    v.update({"InputZeroPoint": layer.input_zp, "HiddenZeroPoint": layer.output_zp,
              "OutputMultiplier": layer.multipliers[0], "OutputShift": layer.shifts[0]})
    return v


def _svdf_typedef(g: dict, nm: str) -> str:
    st = "int16_t" if g["StateBits"] == 16 else "int8_t"
    return (f"typedef tinymind::QSVDF<int8_t, {st}, {g['NumInputs']}, {g['NumUnits']}, {g['Rank']}, "
            f"{g['MemorySize']}> {nm}_type;")


_SVDF_SCALARS = ("InputZeroPoint", "StateZeroPoint", "OutputZeroPoint", "FeatureMultiplier", "FeatureShift",
                 "OutputMultiplier", "OutputShift")


def _svdf_init(feature: str, time: str, biases: str, scalar) -> str:
    """QSVDF's aggregate initializer; scalar(key) spells a parameter as the
    generated code reads it."""
    return "{" + ", ".join([feature, time, biases] + [scalar(k) for k in _SVDF_SCALARS]) + "}"


def _svdf_values(layer) -> dict:
    """Every QSVDF parameter by name."""
    v = dict(layer.geometry)
    v.update({"InputZeroPoint": layer.input_zp, "OutputZeroPoint": layer.output_zp,
              "OutputMultiplier": layer.multipliers[0], "OutputShift": layer.shifts[0]})
    return v


def _sub_typedef(g: dict, nm: str, n) -> str:
    rev = ", true" if g.get("Reversed") else ""
    return f"typedef tinymind::QSubBroadcast<int8_t, int8_t, int8_t, {n}, {g['BroadcastSize']}{rev}> {nm}_type;"


def _minmax_typedef(layer, nm: str, n) -> str:
    return (f"typedef tinymind::QMinMaxBroadcast<int8_t, {n}, {layer.geometry['BroadcastSize']}, "
            f"{'true' if layer.op_type == 'Maximum' else 'false'}> {nm}_type;")


def _dequantized_quotients(box_scale: float, box_zp: int, divisor: float) -> list:
    """dequantized(k - 128) / divisor for the 256 encodings, dequantized in
    float and divided in double, with C++'s infinity or NaN for a divisor of 0."""
    import numpy as np
    f = np.float32
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return [float(np.float64(f(f(box_scale) * f(k - 128 - box_zp))) / np.float64(f(divisor))) for k in range(256)]


def _exp(x: float) -> float:
    """math.exp, with C++'s infinity where Python raises an OverflowError."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def detection_half_size_table(box_scale: float, box_zp: int, size_scale: float) -> list:
    """Mirror qdetection.hpp::buildQDetectionHalfSizeTable: entry k is
    0.5 * exp(dequantized(k - 128) / size_scale), the int8 value dequantized
    in float, the quotient and exp in double (as TFLite Micro decodes)."""
    return [0.5 * _exp(x) for x in _dequantized_quotients(box_scale, box_zp, size_scale)]


def detection_center_table(box_scale: float, box_zp: int, center_scale: float) -> list:
    """Mirror qdetection.hpp::buildQDetectionCenterTable: entry k is
    dequantized(k - 128) / center_scale, the int8 value dequantized in float
    and the quotient taken in double (as TFLite Micro decodes)."""
    return _dequantized_quotients(box_scale, box_zp, center_scale)


def detection_score_threshold(score_scale: float, score_zp: int, threshold: float) -> int:
    """Mirror qDetectionScoreThreshold: the smallest int8 score whose
    dequantized value is at least threshold, or 128."""
    import numpy as np
    f = np.float32
    for v in range(-128, 128):
        if f(f(score_scale) * f(v - score_zp)) >= f(threshold):
            return v
    return 128


def detection_invalid_anchor(layer) -> Optional[int]:
    """Mirror qDetectionBoxesAlwaysValid: the first anchor some int8
    encoding may decode to an empty or non-finite box (which makes TFLite
    Micro fail the operator), or None when none can."""
    import numpy as np
    f = np.float32
    g = layer.geometry
    anchors = np.asarray(g["Anchors"], np.float32).reshape(-1, 4)
    tables = (detection_half_size_table(layer.input_scale, layer.input_zp, g["HScale"]),
              detection_half_size_table(layer.input_scale, layer.input_zp, g["WScale"]))
    centers = (detection_center_table(layer.input_scale, layer.input_zp, g["YScale"]),
               detection_center_table(layer.input_scale, layer.input_zp, g["XScale"]))
    for i, a in enumerate(anchors):
        for axis in range(2):
            size, center = float(a[2 + axis]), float(a[axis])
            with np.errstate(over="ignore", invalid="ignore"):
                # Monotonic in the encoding, decreasing for a negative scale.
                halves = [f(tables[axis][k] * size) for k in (0, 255)]
                reach = [abs(f(centers[axis][k] * size + center)) for k in (0, 255)]
                # Tested first: max() and min() can pass over a NaN.
                ok = bool(np.all(np.isfinite(halves + reach)))
                if ok:
                    narrowest, widest, largest = min(halves), max(halves), max(reach)
                    ok = narrowest > 0 and narrowest >= np.spacing(largest) and np.isfinite(f(largest + widest))
            if not ok:
                return i
    return None


def detection_scratch_bytes(layer) -> int:
    """sizeof(QDetectionPostProcess<...>::Scratch), member by member."""
    g = layer.geometry
    n = g["NumBoxes"]
    per_class = min(g["DetectionsPerClass"], n)
    acc = g["MaxDetections"] + per_class
    off = 0
    for size, align in ((16 * n, 4), (4 * n, 4), (n, 1), (2 * n, 2), (2 * n, 2), (n, 1), (n, 1), (2 * n, 2), (512, 2),
                        (acc, 1), (4 * acc, 4)):
        off = (off + align - 1) // align * align + size
    return (off + 3) // 4 * 4


def input_size(layer) -> Optional[int]:
    g = layer.geometry
    if layer.op_type == "Dense":
        return g["NumInputs"]
    if "InputHeight" in g:
        return g["InputHeight"] * g["InputWidth"] * g["InputChannels"]
    if layer.op_type == "LSTMSequence":
        return g["TimeSteps"] * g["NumInputs"]
    if layer.op_type == "SVDF":
        return g["NumInputs"]
    if layer.op_type == "Slice":
        return g["Outer"] * g["AxisIn"] * g["Inner"]
    if layer.op_type == "Transpose":
        return g["D0"] * g["D1"] * g["D2"] * g["D3"]
    if layer.op_type == "ReduceMax":
        return g["Outer"] * g["Reduce"] * g["Inner"]
    if layer.op_type == "ArgMax":
        return g["Outer"] * g["Axis"] * g["Inner"]
    if "Size" in g and layer.sources:
        # An element-wise layer: Size values in its first operand,
        # BroadcastSize in its second.
        if layer.sources[0] == -1:
            return g["Size"]
        if len(layer.sources) > 1 and layer.sources[1] == -1:
            return g.get("BroadcastSize", g["Size"])
    return layer.model_input_size



def _emit_detection(p: list, body: list, layer, nm: str, box: str, scores: str, offset: int, scratch: int) -> None:
    """A DetectionPostProcess record: QDetectionPostProcess with the anchors
    and half-size tables as constants, its Scratch placed in the arena."""
    g = layer.geometry
    hh = detection_half_size_table(layer.input_scale, layer.input_zp, g["HScale"])
    ww = detection_half_size_table(layer.input_scale, layer.input_zp, g["WScale"])
    yy = detection_center_table(layer.input_scale, layer.input_zp, g["YScale"])
    xx = detection_center_table(layer.input_scale, layer.input_zp, g["XScale"])
    threshold = detection_score_threshold(layer.input_b_scale, layer.input_b_zp, g["ScoreThreshold"])
    anchors = [_f32(v) for v in g["Anchors"]]
    p.append(f"        typedef tinymind::QDetectionPostProcess<{g['NumBoxes']}, {g['NumClassesWithBackground']}, "
             f"{g['NumClasses']}, {g['MaxDetections']}, {'true' if g['RegularNms'] else 'false'}, "
             f"{g['DetectionsPerClass']}, {g['BoxStride']}> {nm}_type;\n")
    p.append(f"        static_assert(sizeof({nm}_type::Scratch) <= {scratch}, \"{nm}: planned scratch\");\n")
    p.append("        // Anchors (y, x, h, w), and per int8 box encoding y / y_scale, x / x_scale,\n"
             "        // 0.5 * exp(h / h_scale) and 0.5 * exp(w / w_scale) (a table shared when equal).\n")
    p.append(f"        constexpr float {nm}_anchors[{len(anchors)}] = {{\n            "
             + _rows(anchors, 4, lambda v: f"{v!r}f") + "\n        };\n")
    names = {}
    for key, table in (("center_y", yy), ("center_x", xx), ("half_h", hh), ("half_w", ww)):
        same = next((n for n, t in names.items() if t == table), None)
        if same is None:
            p.append(f"        constexpr double {nm}_{key}[256] = {{\n            " + _rows(table, 4, repr)
                     + "\n        };\n")
            names[f"{nm}_{key}"] = table
    lookup = {k: next(n for n, t in names.items() if t == table)
              for k, table in (("y", yy), ("x", xx), ("h", hh), ("w", ww))}
    p.append(f"        constexpr {nm}_type {nm}_layer = {{{{{lookup['y']}, {lookup['x']}, {lookup['h']}, {lookup['w']}, "
             f"{nm}_anchors, {_f32(layer.input_b_scale)!r}f, {layer.input_b_zp}, {threshold}, "
             f"{_f32(g['IouThreshold'])!r}f}}}};\n")
    body.append(f"        {{\n"
                f"            model_detail::{nm}_type::Scratch* scratch =\n"
                f"                ::new (static_cast<void*>(arena + {offset})) model_detail::{nm}_type::Scratch;\n"
                f"            model_detail::{nm}_layer.forward({box}, {scores}, output, *scratch);\n"
                f"        }}\n")


def _concat_slices(layer, nm: str) -> list:
    """(C++ type, initializer, blob fields) of each input slice of a Concat
    record: a copy when the input is on the output's grid, else a requantized
    slice with input_scale / output_scale."""
    g = layer.geometry
    out, offset = [], 0
    for k, (c, sc, zp) in enumerate(zip(g["InputChannels"], g["InputScales"], g["InputZeroPoints"])):
        if _f32(sc) == _f32(layer.output_scale) and int(zp) == int(layer.output_zp):
            out.append((f"tinymind::QConcatSlice<int8_t, {g['Pixels']}, {c}, {g['OutputChannels']}, {offset}>",
                        None, []))
        else:
            m, sh = ti.quantize_multiplier(float(sc) / float(layer.output_scale))
            rq = _rq_tuple(m, sh, layer.output_zp)
            out.append((f"tinymind::QConcatSliceRequantized<int8_t, int8_t, {g['Pixels']}, {c}, "
                        f"{g['OutputChannels']}, {offset}>", (int(zp), rq),
                        [BlobField(f"{nm}_{k}_input_zp", "i8", 1, int(zp)),
                         BlobField(f"{nm}_{k}_requantizer", "rq", 1, [rq])]))
        offset += c
    return out


def _pool_pads(g) -> str:
    """The pad template arguments of a pooling layer: none when it is
    unpadded, so unpadded models generate the code they always did."""
    pads = [g.get(k, 0) for k in ("PadTop", "PadBottom", "PadLeft", "PadRight")]
    return "" if not any(pads) else ", " + ", ".join(str(int(v)) for v in pads)


def _pool_accum(g, storage_bits: int) -> str:
    """The accumulator of an average pool: int32_t, or int64_t when a window
    of extreme values would overflow it (detail::PoolSum in cpp/qpool2d.hpp
    refuses the narrower type at compile time)."""
    taps = min(g["KernelHeight"], g["InputHeight"]) * min(g["KernelWidth"], g["InputWidth"])
    return "int32_t" if taps << (storage_bits - 1) <= 1 << 31 else "int64_t"


def _mean_arith(layer, storage_bits: int) -> tuple[str, int, int]:
    """A Mean layer's accumulator type, multiplier and shift.

    TFLite sums in int32_t, and the generated code computes its result bit
    for bit wherever that sum fits for any input values: up to 65,536 int16
    values (zero point 0), or 8,421,504 int8 values (up to 255 each once the
    zero point is subtracted). Past that TFLite's sum can overflow, so there is
    no result to match, and the layer sums in int64_t and rescales with
    Requantizer<int64_t, ...>. That one keeps the multiplier's top 16 bits,
    so a multiplier that folding in 1 / area left below 2^30 is doubled first
    to keep its precision."""
    g = layer.geometry
    area = g["InputHeight"] * g["InputWidth"]
    multiplier, shift = int(layer.multipliers[0]), int(layer.shifts[0])
    if (area * 255 < 1 << 31) if storage_bits == 8 else (area << 15 <= 1 << 31):
        return "int32_t", multiplier, shift
    while 0 < multiplier < 1 << 30 and shift < 31:
        multiplier, shift = 2 * multiplier, shift + 1
    return "int64_t", multiplier, shift


def _rq(m: int, s: int, zp: int, qmin: int = -128, qmax: int = 127) -> str:
    return f"{{{m}, {s}, {zp}, {qmin}, {qmax}}}"


@dataclass
class Int4Dense:
    """A weight layer's weights requantized to per-channel int4 (a dense
    layer's, or a convolution's with each filter flattened)."""
    codes: object          # int8 numpy array [out][in], values -7..7
    scales: list           # per output channel
    biases: object         # int32 numpy array, or None
    multipliers: list
    shifts: list


def requantize_int4(layer) -> Int4Dense:
    """Requantize a Dense, Conv or DepthwiseConv record's int8 weights to
    symmetric per-channel int4: the float weights w = q8 * s8 of each output
    channel (a Dense row, a Conv filter [KH][KW][C], a depthwise channel's
    [KH][KW]) get scale max |w| / 7 and codes round(w / s4) in -7..7 (ties
    away from zero, as quantizeInt4PerChannel). The bias moves to the new
    accumulator scale input_scale * s4, and each requantizer to
    input_scale * s4 / output_scale. codes keeps the record's weight shape.

    s4 is finer than s8 in a channel whose int8 codes are all below 7, up to
    7 times, and its bias grows by as much. Raises when the bias, or the sum
    it starts, then no longer fits int32."""
    import numpy as np
    w8 = layer.weight.astype(np.float64).reshape(layer.weight.shape[0], -1)
    out_ch = w8.shape[0]
    s8 = layer.weight_scales if layer.per_channel else list(layer.weight_scales) * out_ch
    codes = np.zeros(w8.shape, dtype=np.int8)
    scales, multipliers, shifts = [], [], []
    biases = None if layer.bias is None else np.zeros(out_ch, dtype=np.int64)
    for o in range(out_ch):
        wf = w8[o] * float(s8[o])
        largest = float(np.max(np.abs(wf)))
        s4 = largest / 7.0 if largest > 0.0 else float(s8[o])
        scales.append(s4)
        codes[o] = [max(-7, min(7, ti.lround(v / s4))) for v in wf.tolist()]
        if biases is not None:
            biases[o] = ti.bias_to_int32(float(layer.bias[o]) * float(s8[o]), s4, f"{layer.name} (int4)", o)
        reach = int(np.abs(codes[o].astype(np.int64)).sum()) * max(127 - layer.input_zp, 128 + layer.input_zp)
        reach += 0 if biases is None else abs(int(biases[o]))
        if reach > 0x7FFFFFFF:
            raise ValueError(f"{layer.name} (int4): the sum of output channel {o} can reach {reach}, "
                             "past the int32 accumulator; keep the layer int8")
        m, sh = ti.quantize_multiplier(layer.input_scale * s4 / layer.output_scale)
        multipliers.append(m)
        shifts.append(sh)
    return Int4Dense(codes=codes.reshape(layer.weight.shape), scales=scales, biases=biases,
                     multipliers=multipliers, shifts=shifts)


# The name #299 shipped, for dense layers.
requantize_dense_int4 = requantize_int4


def pack_int4(values) -> list:
    """TFLite / ONNX int4 packing: element k in the low nibble of byte k / 2
    when k is even, the high nibble when odd (as packInt4)."""
    flat = [int(v) & 15 for v in values]
    out = []
    for b in range((len(flat) + 1) // 2):
        low = flat[2 * b]
        high = flat[2 * b + 1] if 2 * b + 1 < len(flat) else 0
        out.append(low | (high << 4))
    return out


@dataclass
class Palette:
    """A weight layer's int8 codes clustered to at most 2^bits values per
    table (palettize_int8()): the per-element table indices, the tables (each
    padded to `stride` entries) and the codes the layer then computes with."""
    bits: int
    per_channel: bool
    stride: int            # entries per value table: the longest table
    indices: object        # uint8 numpy array, the record's weight shape
    tables: list           # one list of int8 values per table
    codes: object          # int8 numpy array: tables[...][indices], the weight shape


def _cluster_1d(values, counts, k: int):
    """Optimal 1-D k-means of the distinct sorted integers `values` with
    multiplicities `counts` into at most k contiguous groups (dynamic
    programming over the sorted values, exact minimum of the weighted sum of
    squared errors). Returns each value's group and each group's center,
    the weighted mean rounded to the nearest integer (ties to even)."""
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    u = len(v)
    if u <= k:
        return np.arange(u), [int(x) for x in values]
    s0 = np.concatenate(([0.0], np.cumsum(c)))
    s1 = np.concatenate(([0.0], np.cumsum(c * v)))
    s2 = np.concatenate(([0.0], np.cumsum(c * v * v)))
    # cost[i, j]: the error of one group holding values i..j (j >= i).
    i = np.arange(u)[:, None]
    j = np.arange(u)[None, :]
    w = s0[j + 1] - s0[i]
    m1 = s1[j + 1] - s1[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = (s2[j + 1] - s2[i]) - np.where(w > 0, m1 * m1 / w, 0.0)
    cost = np.where(j >= i, np.maximum(cost, 0.0), np.inf)
    # best[g][j]: least error of values 0..j in g + 1 groups; arg = start of the last group.
    best = cost[0].copy()
    starts = []
    for _ in range(1, k):
        total = best[:-1, None] + cost[1:, :]          # row i - 1: groups end at i - 1, the last is i..j
        total = np.vstack([np.full((1, u), np.inf), total])
        start = np.argmin(total, axis=0)
        best = total[start, np.arange(u)]
        starts.append(start)
    groups = np.zeros(u, dtype=np.int64)
    centers = []
    end = u - 1
    bounds = []
    for start in reversed(starts):
        first = int(start[end])
        bounds.append((first, end))
        end = first - 1
    bounds.append((0, end))
    bounds.reverse()
    for g, (a, b) in enumerate(bounds):
        groups[a:b + 1] = g
        mean = (s1[b + 1] - s1[a]) / (s0[b + 1] - s0[a])
        centers.append(int(np.clip(np.round(mean), -128, 127)))
    return groups, centers


def palettize_int8(codes, bits: int, per_channel: bool = True) -> Palette:
    """Cluster int8 weight codes (a record's weight array, output channels
    on axis 0) to at most 2^bits values per output channel (per_channel) or
    in the whole tensor, by optimal 1-D k-means over the codes themselves.
    The scales, biases and requantizers are untouched: the clustered codes
    are int8 codes on the same grid. A channel with at most 2^bits distinct
    codes keeps them exactly (TFLite Micro's lossless LUT compression)."""
    import numpy as np
    if not 1 <= bits <= 7:
        raise ValueError(f"palette bits must be 1 to 7, not {bits}")
    w = np.asarray(codes).astype(np.int64)
    flat = w.reshape(w.shape[0], -1) if per_channel else w.reshape(1, -1)
    indices = np.zeros(flat.shape, dtype=np.uint8)
    out = np.zeros(flat.shape, dtype=np.int8)
    tables = []
    for r in range(flat.shape[0]):
        values, inverse, counts = np.unique(flat[r], return_inverse=True, return_counts=True)
        groups, centers = _cluster_1d(values.tolist(), counts.tolist(), 1 << bits)
        idx = groups[inverse.reshape(-1)]
        indices[r] = idx
        out[r] = np.asarray(centers, dtype=np.int64)[idx]
        tables.append(centers)
    stride = max(len(t) for t in tables)
    tables = [t + [0] * (stride - len(t)) for t in tables]
    return Palette(bits=bits, per_channel=per_channel, stride=stride,
                   indices=indices.reshape(w.shape), tables=tables, codes=out.reshape(w.shape))


def layer_palettes(layers, palette_bits: Optional[int], palette_per_channel: bool, lut_ok: bool = True) -> dict:
    """The layers to run over palettized weights: layer index -> (bits,
    per_channel). palette_bits palettizes every Dense, Conv and
    DepthwiseConv record. Without it, a record whose source stored its
    weights as a lookup table (weight_lut_bits, TFLite Micro's DECODE LUT
    compression) keeps that index width when lut_ok and its codes fit it
    without loss: one table per output channel if every channel has at
    most 2^bits distinct codes and the source kept per-channel tables, else
    one table if the whole tensor does. A table along another axis than the
    output channel (TFLite Micro allows the last one) is re-cut that way.
    Anything else keeps plain int8 weights, so the result is always the
    source's."""
    import numpy as np
    kinds = ("Dense", "Conv", "DepthwiseConv")
    if palette_bits is not None:
        return {i: (palette_bits, palette_per_channel) for i, l in enumerate(layers) if l.op_type in kinds}
    out = {}
    if not lut_ok:
        return out
    for i, layer in enumerate(layers):
        bits = getattr(layer, "weight_lut_bits", None)
        if bits is None or layer.op_type not in kinds or layer.weight is None or _is_general_conv(layer):
            continue
        k = 1 << int(bits)
        w = np.asarray(layer.weight).reshape(np.asarray(layer.weight).shape[0], -1)
        if layer.weight_lut_per_channel and all(len(np.unique(r)) <= k for r in w):
            out[i] = (int(bits), True)
        elif len(np.unique(w)) <= k:
            out[i] = (int(bits), False)
    return out


def pack_palette_indices(indices, bits: int) -> list:
    """TFLite Micro's LUT index packing (as packPaletteIndices): one
    big-endian bit stream, element 0 in the most significant bits of byte 0,
    trailing bits 0."""
    stream = 0
    n = 0
    for v in indices:
        stream = (stream << bits) | (int(v) & ((1 << bits) - 1))
        n += bits
    pad = (-n) % 8
    stream <<= pad
    return list(stream.to_bytes((n + pad) // 8, "big")) if n else []


@dataclass
class GeneratedModel:
    plan: MemoryPlan
    sizes: dict
    input_size: int
    output_size: int
    weight_bytes: int = 0      # int8 / int4 weight bytes the layers read
    int4_layers: list = field(default_factory=list)
    palette_layers: dict = field(default_factory=dict)   # layer index -> Palette
    blob: Optional["WeightsBlob"] = None   # weights_blob=True: these records' blob
    stream: Optional["StreamPlan"] = None   # set for a streaming model
    train: Optional["TrainPlan"] = None     # set for a trainable model
    stateful: bool = False   # forward() takes a ModelState (an SVDF model)
    adapted: list = field(default_factory=list)   # indices of the layers forwardAdapted() adapts
    overlapped: list = field(default_factory=list)   # (layer, input, gap): outputs written over their input
    overlap: dict = field(default_factory=dict)   # layer -> bytes its output must start below its input
    banded: dict = field(default_factory=dict)    # layer -> rows per band (QBanded), overlap="all"
    row_stream: int = 0   # layers 0 to row_stream - 1 run as one row-streamed stage (cpp/qrowband.hpp)
    row_windows: dict = field(default_factory=dict)   # stage output -> rows its window keeps
    reconstruction: Optional[tuple] = None   # reconstruction=True: (multiplier, input zp, output zp)


# ----------------------------------------------------------------------------
# Streaming: one new input frame per call.
# ----------------------------------------------------------------------------

# Records that slide a window over their input; along the time axis the
# window is what a streaming model keeps a history for.
WINDOWED_OPS = ("Conv", "DepthwiseConv", "AveragePool", "MaxPool", "AvgPool2D")
PER_FRAME_OPS = ("Relu", "Sigmoid", "Tanh", "Add", "LeakyRelu", "Elu", "Lookup")


@dataclass
class StreamPlan:
    """How a model over a window of frames runs one new frame at a time.

    The whole-window model reads T frames along one spatial axis (time) and
    every layer is a function of the frames it covers. With stride 1 and no
    padding along time, the newest frame of each layer's output depends only
    on the newest frames of its input, so each call computes one frame per
    layer: a layer that slides a window of K frames over a tensor reads that
    tensor's last K frames, which the model keeps, between calls, in a
    history of frames (the state). Each output frame goes through the same
    kernel and the same requantizer as in the whole-window model, so the
    streamed output equals the whole-window output for the window that ends
    at the newest frame, bit for bit, once receptive_frames frames have
    arrived.

    time_axis    : "H" (tensors [T][W][C], a frame is W * C values) or "W"
                   (tensors [1][T][C], a frame is C values).
    frames       : tensor -> frames it spans in the whole-window model (-1 is
                   the model input).
    frame_size   : tensor -> values per frame.
    window       : layer -> frames of its first input it reads per call (1 for
                   a per-frame layer).
    history      : tensor -> frames kept, for every tensor some layer reads
                   more than one frame of.
    state_offset : tensor -> offset of its history in the state.
    state_size   : bytes of state.
    receptive_frames : input frames the newest output frame depends on.
    """

    time_axis: str
    frames: dict
    frame_size: dict
    window: dict
    history: dict
    state_offset: dict
    state_size: int
    receptive_frames: int


def _out_shape(layer, shapes: dict) -> tuple:
    g = layer.geometry
    if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
        return (g["OutputHeight"], g["OutputWidth"], g["NumFilters"])
    if layer.op_type in ("MaxPool", "AvgPool2D"):
        return (g["OutputHeight"], g["OutputWidth"], g["InputChannels"])
    if layer.op_type == "Mean":
        return (1, 1, g["InputChannels"])
    if layer.op_type == "Dense":
        return (1, 1, g["NumOutputs"])
    if layer.op_type == "Pad":
        return _pad_output_shape(g)
    if layer.op_type in ("ReduceMax", "ArgMax"):
        return (1, 1, g["Outer"] * g["Inner"])
    if layer.op_type in RESIZE_OPS:
        return (g["OutputHeight"], g["OutputWidth"], g["InputChannels"])
    if layer.op_type == "Slice":
        return (1, 1, g["Outer"] * g["Length"] * g["Inner"])
    if layer.op_type == "Transpose":
        d = [g[f"D{g[f'P{k}']}"] for k in range(4)]
        return (d[0] * d[1], d[2], d[3])
    if layer.op_type == "BatchMatMul":
        return (g["Batches"], g["M"], g["N"])
    if layer.op_type == "LSTMSequence":
        return (1, g["TimeSteps"], g["NumHidden"])
    if layer.op_type == "SVDF":
        return (1, 1, g["NumUnits"])
    return shapes[layer.sources[0]]


def plan_stream(layers, alignment: int = 4):
    """Rewrite a whole-window model's records to run one frame per call.
    Returns (records, StreamPlan); the records are copies, the windowed ones
    covering K frames of time instead of the whole window.

    Raises ValueError for a model that cannot stream exactly: one whose input
    spans one frame, a layer that strides or pads along time, a softmax over
    more than one frame, or a reshape that moves the time axis."""
    import copy

    first = next(l for l in layers if -1 in l.sources)
    g0 = first.geometry
    if first.op_type not in WINDOWED_OPS or first.sources[0] != -1:
        raise ValueError(f"{first.name}: a streaming model's first layer must be a convolution or pool "
                         "over the time axis")
    in_shape = (g0["InputHeight"], g0["InputWidth"], g0["InputChannels"])
    if in_shape[0] > 1:
        axis = "H"
    elif in_shape[1] > 1:
        axis = "W"
    else:
        raise ValueError("the model's input is a single frame: there is nothing to stream")

    def split(shape):
        h, w, c = shape
        if axis == "H":
            return h, w * c
        if h != 1:
            raise ValueError("with time along W every tensor must have height 1")
        return w, c

    shapes = {-1: in_shape}
    frames, fsize = {}, {}
    frames[-1], fsize[-1] = split(in_shape)
    window, need = {}, {}
    receptive = {-1: 1}
    out = []
    for i, layer in enumerate(layers):
        rec = copy.copy(layer)
        rec.geometry = dict(layer.geometry)
        g = rec.geometry
        j = layer.sources[0]
        t_in = frames[j]
        win = 1
        if t_in == 1:
            # Every frame-1 tensor is the whole tensor: the layer runs as it is.
            shape = _out_shape(layer, shapes)
            t_out, f_out = 1, int(shape[0] * shape[1] * shape[2])
        elif layer.op_type in WINDOWED_OPS:
            view = (g["InputHeight"], g["InputWidth"], g["InputChannels"])
            if split(view) != (t_in, fsize[j]):
                raise ValueError(f"{layer.name}: reads its input with a different time layout "
                                 "(a reshape across the time axis cannot stream)")
            if axis == "H":
                k, stride = g["KernelHeight"], g["StrideH"]
                pads = (g.get("PadTop", 0), g.get("PadBottom", 0))
            else:
                k, stride = g["KernelWidth"], g["StrideW"]
                pads = (g.get("PadLeft", 0), g.get("PadRight", 0))
            if stride != 1:
                raise ValueError(f"{layer.name}: strides along time ({stride}); a streaming model "
                                 "needs stride 1 there")
            if pads != (0, 0):
                raise ValueError(f"{layer.name}: pads along time {pads}; a streaming model needs "
                                 "VALID padding there")
            if axis == "H":
                g["InputHeight"], g["OutputHeight"] = k, 1
            else:
                g["InputWidth"], g["OutputWidth"] = k, 1
            shape = _out_shape(layer, shapes)
            t_out, f_out = split(shape)
            win = k
        elif layer.op_type in ("Dense", "Mean"):
            if layer.op_type == "Dense" and g["NumInputs"] != t_in * fsize[j]:
                raise ValueError(f"{layer.name}: reads {g['NumInputs']} values of a "
                                 f"{t_in * fsize[j]}-value input")
            if layer.op_type == "Mean":
                view = (g["InputHeight"], g["InputWidth"], g["InputChannels"])
                if split(view) != (t_in, fsize[j]):
                    raise ValueError(f"{layer.name}: reads its input with a different time layout")
            shape = _out_shape(layer, shapes)
            t_out, f_out, win = 1, int(shape[0] * shape[1] * shape[2]), t_in
        elif layer.op_type in PER_FRAME_OPS:
            for s in layer.sources[1:]:
                if (frames[s], fsize[s]) != (t_in, fsize[j]):
                    raise ValueError(f"{layer.name}: adds tensors of different time extents")
            shape = shapes[j]
            t_out, f_out = t_in, fsize[j]
        else:
            raise ValueError(f"{layer.name}: a {layer.op_type} over {t_in} frames cannot stream")
        shapes[i] = shape
        frames[i], fsize[i] = t_out, f_out
        window[i] = win
        if win > 1:
            need[j] = max(need.get(j, 1), win)
        receptive[i] = max(receptive[s] for s in layer.sources) + win - 1
        out.append(rec)

    offsets, size = {}, 0
    for j in sorted(need):
        offsets[j] = size
        size += _align(need[j] * fsize[j], alignment)
    plan = StreamPlan(time_axis=axis, frames=frames, frame_size=fsize, window=window, history=need,
                      state_offset=offsets, state_size=size, receptive_frames=receptive[len(layers) - 1])
    return out, plan


def _is_general_conv(layer) -> bool:
    """A Conv record with dilation or groups (QConv2DGeneral)."""
    g = layer.geometry or {}
    return layer.op_type == "Conv" and (g.get("DilationH", 1) != 1 or g.get("DilationW", 1) != 1
                                        or g.get("Groups", 1) != 1)


def _general_conv_typedef(g, nm: str) -> str:
    return (f"typedef tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, {g['InputHeight']}, {g['InputWidth']}, "
            f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
            f"{g['NumFilters']}, {g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, "
            f"{g.get('DilationH', 1)}, {g.get('DilationW', 1)}, {g.get('Groups', 1)}> {nm}_type;")


def _conv_transpose_typedef(g, nm: str) -> str:
    return (f"typedef tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, {g['InputHeight']}, {g['InputWidth']}, "
            f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
            f"{g['NumFilters']}, {g['PadTop']}, {g['PadLeft']}, {g['OutputHeight']}, {g['OutputWidth']}> {nm}_type;")


def _is_pointwise(layer) -> bool:
    if _is_general_conv(layer):
        return False
    g = layer.geometry
    return (g["KernelHeight"] == 1 and g["KernelWidth"] == 1 and g["StrideH"] == 1 and g["StrideW"] == 1
            and (g["PadTop"], g["PadBottom"], g["PadLeft"], g["PadRight"]) == (0, 0, 0, 0))


def _row_stage(layers, stage: int, chunks, ptr, windows: dict, act: str) -> str:
    """forward()'s code for a row-streamed stage of the first `stage`
    layers (see emit_model_header's row_stream): a loop that runs, each
    turn, the last layer of the stage whose next output row's input rows
    exist. A layer runs only when the next one needs its row, so a window of
    the rows its reader reads at once never drops a row still to be read
    (QRowWindow in cpp/qrowband.hpp)."""
    names = [ti.sanitize(layers[i].name) for i in range(stage)]
    for i, nm in enumerate(names):
        call = chunks[i].strip()
        if not re.fullmatch(r"model_detail::" + re.escape(nm) + r"_layer\.forward\([^;]*\);", call):
            raise ValueError(f"{layers[i].name}: a row-streamed stage runs only a layer's forward(), "
                             f"not {call!r}")
    ind = "            "
    out = [f"        // Layers 0 to {stage - 1}: one row-streamed stage. Each layer's output rows\n"
           "        // are computed as the next layer needs them, into a window of the rows\n"
           f"        // that layer reads at once; only {names[-1]}'s output exists in full.\n"
           "        {\n"]
    for i, nm in enumerate(names):
        out.append(f"{ind}typedef tinymind::QRowBandRun<model_detail::{nm}_type, 1> rows{i};\n")
    for j in range(stage - 1):
        out.append(f"{ind}static_assert(rows{j + 1}::windowRows() == {windows[j]}, \"{names[j]}: window rows\");\n")
        out.append(f"{ind}tinymind::QRowWindow<{act}, rows{j}::OutputRowSize, {windows[j]}> window{j} = "
                   f"{{{ptr(j)}, 0, 0}};\n")
    out.append(f"{ind}std::size_t done[{stage}] = {{{', '.join('0' for _ in range(stage))}}};\n")
    last = stage - 1
    out.append(f"{ind}while (done[{last}] < rows{last}::Bands::Count)\n{ind}{{\n")
    ind2 = ind + "    "
    for i in range(last, -1, -1):
        if i == 0:
            src = f"input + rows0::Bands::start(done[0]) * rows0::InputRowSize"
        else:
            src = f"window{i - 1}.row(rows{i}::Bands::start(done[{i}]))"
        dst = (f"window{i}.push()" if i < last
               else f"{ptr(last)} + done[{last}] * rows{last}::BandRows * rows{last}::OutputRowSize")
        if i == last:
            head = f"if (done[{i - 1}] >= rows{i}::inputEnd(done[{i}]))"
        elif i > 0:
            head = f"else if (done[{i - 1}] >= rows{i}::inputEnd(done[{i}]))"
        else:
            head = "else"
        out.append(f"{ind2}{head}\n{ind2}{{\n"
                   f"{ind2}    rows{i}::run(model_detail::{names[i]}_layer, done[{i}], {src}, {dst});\n"
                   f"{ind2}    ++done[{i}];\n{ind2}}}\n")
    out.append(f"{ind}}}\n        }}\n")
    return "".join(out)


def _slide(stream, j: int, name: str) -> str:
    """Move tensor j's history one frame back, making room for its newest."""
    k, f, off = stream.history[j], stream.frame_size[j], stream.state_offset[j]
    return (f"        // Slide {name}'s history one frame.\n"
            f"        for (std::size_t b = 0; b < {(k - 1) * f}; ++b)\n        {{\n"
            f"            state[{off} + b] = state[{off + f} + b];\n        }}\n")


def _rows(values, per_row: int, fmt=str) -> str:
    rows = [", ".join(fmt(v) for v in values[r:r + per_row]) for r in range(0, len(values), per_row)]
    return ",\n            ".join(rows)


def _svdf_entry_reach(layer):
    """The lowest and the highest feature value each of an SVDF's filters can
    reach before its zero point is added, limited to the state's type."""
    import numpy as np
    g = layer.geometry
    top = 1 << (g["StateBits"] - 1)
    feature = np.asarray(layer.weight, dtype=np.int64).reshape(g["NumUnits"] * g["Rank"], -1)
    x_low, x_high = -128 - layer.input_zp, 127 - layer.input_zp
    ratio = g["FeatureMultiplier"] / 2.0 ** (31 + g["FeatureShift"])
    reach = lambda a, b: np.where(feature > 0, feature * a, feature * b).sum(axis=1) * ratio
    return (np.maximum(-top, np.floor(reach(x_low, x_high))).astype(np.int64),
            np.minimum(top - 1, np.ceil(reach(x_high, x_low))).astype(np.int64))


def svdf_entry_can_leave(layer) -> bool:
    """Whether some input gives an SVDF with an int8 state a history entry,
    feature value plus zero point, that does not fit int8."""
    g = layer.geometry
    if g["StateBits"] != 8:
        return False
    low, high = _svdf_entry_reach(layer)
    return bool(low.min() + g["StateZeroPoint"] < -128 or high.max() + g["StateZeroPoint"] > 127)


def svdf_time_sum_bound(layer) -> int:
    """The largest magnitude an SVDF's time step can sum to: each history
    entry at whichever end its filter's feature product can reach, plus the
    bias. Frames are independent, so some stream comes close to it."""
    import numpy as np
    g = layer.geometry
    filters = g["NumUnits"] * g["Rank"]
    top = 1 << (g["StateBits"] - 1)
    if g["StateBits"] == 8:
        low = np.full(filters, -top - g["StateZeroPoint"], dtype=np.int64)
        high = np.full(filters, top - 1 - g["StateZeroPoint"], dtype=np.int64)
    else:
        low, high = _svdf_entry_reach(layer)
    time = np.asarray(layer.time_weight, dtype=np.int64).reshape(filters, -1)
    a, b = time * low[:, None], time * high[:, None]
    units = lambda v: v.sum(axis=1).reshape(g["NumUnits"], -1).sum(axis=1) + np.asarray(layer.bias, dtype=np.int64)
    return max(int(units(np.maximum(a, b)).max()), -int(units(np.minimum(a, b)).min()))


def check_weighted_sums(layers) -> None:
    """Refuse a weight layer whose int32 accumulator some input overflows.

    The largest magnitude a channel's sum can reach is the sum of its
    |weights| times the farthest an input lies from its zero point, plus the
    |bias|. That takes about 66,000 inputs of full-scale int8 weights, and
    TFLite Micro's accumulator overflows there too. The bound comes from the
    layer's own weights, so a larger layer whose weights are small passes.

    TFLite Micro also sums a 16x8 layer with an int32 bias in int32, and more
    than 516 full-scale weights can pass it. tinymind forms the exact sum and
    limits it to int32, so such a layer only warns that its outputs can then
    differ from TFLite Micro's, whose sum wraps.

    The same holds for an SVDF's time step, which any SVDF with an int16 state
    can take past int32 on some stream, and for an int8 state's entries, which
    TFLite Micro stores wrapped. A model warns once for each, for the layer
    whose sum can go furthest past and for the first whose entries can."""
    import numpy as np
    for layer in layers:
        if layer.op_type not in ("Conv", "DepthwiseConv", "AveragePool", "Dense", "ConvTranspose", "SVDF"):
            continue
        wide = layer.activation_bits == 16
        if wide and _bias_accumulator(layer) != "int32_t":
            continue
        weight = np.asarray(layer.weight, dtype=np.int64)
        largest = np.abs(weight).reshape(weight.shape[0], -1).sum(axis=1)
        top = 32768 if wide else 128
        largest = largest * max(top - 1 - layer.input_zp, top + layer.input_zp)
        # An SVDF adds its bias later, to the time step's sum.
        if layer.bias is not None and layer.op_type != "SVDF":
            largest = largest + np.abs(np.asarray(layer.bias, dtype=np.int64).reshape(-1))
        if int(largest.max()) <= 0x7FFFFFFF:
            continue
        what = (f"{layer.name}: the sum of output channel {int(largest.argmax())} can reach {int(largest.max())}, "
                "past the int32 accumulator")
        if not wide:
            raise ValueError(f"{what}; split the layer or shrink its weights")
        warnings.warn(f"{what}; it is then limited to int32, and the output differs from TFLite Micro's, whose sum "
                      "wraps. Convert the model with int64 biases to avoid both", stacklevel=3)
    bounds = [(svdf_time_sum_bound(l), l.name) for l in layers if l.op_type == "SVDF"]
    if bounds and max(bounds)[0] > 0x7FFFFFFF:
        reach, name = max(bounds)
        warnings.warn(f"{name}: an SVDF whose 32-bit sum over its history can reach {reach / 2.0 ** 31:.1f} times "
                      "the int32 limit; past it the sum is limited to int32, and the output differs from TFLite "
                      "Micro's, whose sum wraps. Check the model's outputs on real streams, or convert it with an "
                      "int8 state", stacklevel=3)
    leaving = [l.name for l in layers if l.op_type == "SVDF" and svdf_entry_can_leave(l)]
    if leaving:
        warnings.warn(f"{leaving[0]}: an SVDF whose int8 state can be given a value outside [-128, 127]; it is then "
                      "stored as the nearest of the two, and the outputs that use it differ from TFLite Micro's, which "
                      "stores it wrapped", stacklevel=3)


def _bias_accumulator(layer) -> str:
    """The accumulator of a native 16x8 weight record: int64 for an int64
    bias or none (TFLite Micro's default for 16x8), int32 for an int32 bias,
    which TFLite Micro then accumulates and requantizes in 32 bits."""
    if layer.bias is not None and str(layer.bias.dtype) == "int32":
        return "int32_t"
    return "int64_t"


def _emit_layer_16x8_native(p: list, body: list, layer, nm: str, k: str, src: str, dst: str, n: int, ptr) -> int:
    """One record of a 16x8 model imported as such (activation_bits 16 on
    the record): its int16 grids, clamps, biases and requantizers are the
    source's, used as they are. Appends its constants to p and its call to
    body; returns the int8 weight bytes it reads."""
    g = layer.geometry
    op = layer.op_type
    if op in ("Conv", "DepthwiseConv", "Dense"):
        acc = _bias_accumulator(layer)
        bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
        entries = [_rq(m, sh, 0, layer.act_min, layer.act_max) for m, sh in zip(layer.multipliers, layer.shifts)]
        types = f"int16_t, int8_t, {acc}, int16_t"
        per_channel = layer.per_channel or op == "DepthwiseConv"
        if per_channel:
            count = g["NumFilters"] if op != "Dense" else g["NumOutputs"]
            if len(entries) == 1:
                entries = entries * count
            p.append(f"        constexpr tinymind::Requantizer<{acc}, int16_t> {nm}_requantizers[{count}] = {{\n"
                     "            " + _rows(entries, 3) + "\n        };\n")
        if op == "Dense" and not layer.per_channel:
            p.append(f"        typedef tinymind::QDense<{types}, {g['NumInputs']}, {g['NumOutputs']}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {entries[0]}}};\n")
            p.append(f"        static_assert({nm}_type::OutputLength == {n}, \"{nm}: output size\");\n")
        elif op == "DepthwiseConv":
            dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                    f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            p.append(f"        typedef tinymind::QDepthwiseConv2D<{types}, {dims}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        else:
            if op == "Conv":
                dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                        f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                        f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            else:
                dims = f"1, 1, {g['NumInputs']}, 1, 1, 1, 1, {g['NumOutputs']}"
            if per_channel:
                p.append(f"        typedef tinymind::QConv2DPerChannel<{types}, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {nm}_requantizers}};\n")
            else:
                p.append(f"        typedef tinymind::QConv2D<{types}, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {entries[0]}}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return int(layer.weight.size)
    if op == "MaxPool":
        p.append(f"        typedef tinymind::QMaxPool2D<int16_t, {g['InputHeight']}, {g['InputWidth']}, "
                 f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                 f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
        p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return 0
    if op == "AvgPool2D":
        if g["KernelHeight"] == g["InputHeight"] and g["KernelWidth"] == g["InputWidth"] and not _pool_pads(g):
            p.append(f"        typedef tinymind::QGlobalAvgPool2D<int16_t, {_pool_accum(g, 16)}, {g['InputHeight']}, "
                     f"{g['InputWidth']}, {g['InputChannels']}> {nm}_type;\n")
        else:
            p.append(f"        typedef tinymind::QAvgPool2D<int16_t, {_pool_accum(g, 16)}, {g['InputHeight']}, "
                     f"{g['InputWidth']}, "
                     f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                     f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.act_min}, {layer.act_max}}};\n")
        p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return 0
    if op == "Mean":
        area = g["InputHeight"] * g["InputWidth"]
        ch = g["InputChannels"]
        acc, mult, shift = _mean_arith(layer, 16)
        p.append(f"        constexpr tinymind::Requantizer<{acc}, int16_t> {nm}_requantizer = "
                 f"{_rq(mult, shift, 0, layer.act_min, layer.act_max)};\n")
        body.append(f"        for (std::size_t c = 0; c < {ch}; ++c)\n        {{\n"
                    f"            {acc} sum = 0;\n"
                    f"            for (std::size_t j = 0; j < {area}; ++j)\n            {{\n"
                    f"                sum += static_cast<int32_t>({src}[j * {ch} + c]);\n"
                    f"            }}\n"
                    f"            {dst}[c] = model_detail::{nm}_requantizer.apply(sum);\n"
                    f"        }}\n")
        return 0
    if op == "Add":
        if layer.weight is not None or (g or {}).get("BroadcastSize", n) != n:
            raise ValueError(f"{layer.name}: a 16x8 Add of a broadcast or constant operand is not supported")
        a = qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale, left_shift=15)
        p.append(f"        typedef tinymind::QAdd<int16_t, int16_t, int16_t, {n}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{0, 0, 15, "
                 f"{a['input_a_multiplier']}, {a['input_a_shift']}, "
                 f"{a['input_b_multiplier']}, {a['input_b_shift']}, "
                 f"{{{a['output_multiplier']}, {a['output_shift']}, 0, {layer.act_min}, {layer.act_max}}}}};\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {ptr(layer.sources[1])}, {dst});\n")
        return 0
    if op in ("Sigmoid", "Tanh"):
        fn = "qSigmoidInt16" if op == "Sigmoid" else "qTanhInt16"
        body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                    f"            {dst}[j] = tinymind::{fn}({src}[j], {layer.multipliers[0]}, {layer.shifts[0]});\n"
                    f"        }}\n")
        return 0
    if op == "Softmax":
        mult, shift = softmax16_params(layer.input_scale, layer.beta)
        rows = softmax_rows(layer)
        p.append(f"        typedef tinymind::QSoftmaxInt16<{rows}, {n // rows}, tinymind::QSoftmaxInt16MicroTables> "
                 f"{nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{{mult}, {shift}}};\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return 0
    if op == "Relu":
        body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                    f"            {dst}[j] = tinymind::qrelu<int16_t>({src}[j], 0);\n"
                    f"        }}\n")
        return 0
    raise ValueError(f"{layer.name}: no 16x8 code generation for {op}")


def _emit_layer_16x8(p: list, body: list, layer, nm: str, k: str, src: str, dst: str, n: int, ptr) -> int:
    """One record of a 16x8 model (see emit_model_header's activation_bits).
    Appends its constants to p and its call to body; returns the int8 weight
    bytes it reads."""
    if layer.activation_bits == 16:
        return _emit_layer_16x8_native(p, body, layer, nm, k, src, dst, n, ptr)
    g = layer.geometry
    op = layer.op_type
    if op in ("Conv", "DepthwiseConv", "AveragePool", "Dense"):
        q = requantize_16x8(layer)
        bias = "nullptr"
        if q.biases is not None:
            p.append(f"        constexpr int64_t {nm}_biases16[{len(q.biases)}] = {{\n            "
                     + _rows(q.biases, 6) + "\n        };\n")
            bias = f"{nm}_biases16"
        entries = [f"{{{m}, {sh}, 0, {q.qmin}, {q.qmax}}}" for m, sh in zip(q.multipliers, q.shifts)]
        per_channel = layer.per_channel or op in ("DepthwiseConv", "AveragePool")
        if per_channel:
            count = g["NumFilters"] if op != "Dense" else g["NumOutputs"]
            if len(entries) == 1:
                entries = entries * count
            p.append(f"        constexpr tinymind::Requantizer<int64_t, int16_t> {nm}_requantizers[{count}] = {{\n"
                     "            " + _rows(entries, 3) + "\n        };\n")
        types = "int16_t, int8_t, int64_t, int16_t"
        if op == "Dense" and not layer.per_channel:
            p.append(f"        typedef tinymind::QDense<{types}, {g['NumInputs']}, {g['NumOutputs']}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {entries[0]}}};\n")
            p.append(f"        static_assert({nm}_type::OutputLength == {n}, \"{nm}: output size\");\n")
        elif op in ("DepthwiseConv", "AveragePool"):
            dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                    f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            p.append(f"        typedef tinymind::QDepthwiseConv2D<{types}, {dims}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        else:
            if op == "Conv":
                dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                        f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                        f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            else:
                dims = f"1, 1, {g['NumInputs']}, 1, 1, 1, 1, {g['NumOutputs']}"
            if per_channel:
                p.append(f"        typedef tinymind::QConv2DPerChannel<{types}, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {nm}_requantizers}};\n")
            else:
                p.append(f"        typedef tinymind::QConv2D<{types}, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, 0, {entries[0]}}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return int(layer.weight.size)
    if op == "MaxPool":
        p.append(f"        typedef tinymind::QMaxPool2D<int16_t, {g['InputHeight']}, {g['InputWidth']}, "
                 f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                 f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
        p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return 0
    if op == "Add":
        g = layer.geometry or {}
        if layer.weight is not None or g.get("BroadcastSize", n) != n:
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a broadcast or constant Add")
        ga = int16_grid(layer.input_scale, layer.input_zp)
        gb = int16_grid(layer.input_b_scale, layer.input_b_zp)
        go = int16_grid(layer.output_scale, layer.output_zp)
        a = qadd_params(ga.scale, gb.scale, go.scale, left_shift=15)
        p.append(f"        typedef tinymind::QAdd<int16_t, int16_t, int16_t, {n}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{0, 0, 15, "
                 f"{a['input_a_multiplier']}, {a['input_a_shift']}, "
                 f"{a['input_b_multiplier']}, {a['input_b_shift']}, "
                 f"{{{a['output_multiplier']}, {a['output_shift']}, 0, {go.qmin}, {go.qmax}}}}};\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {ptr(layer.sources[1])}, {dst});\n")
        return 0
    if op in ("Sigmoid", "Tanh"):
        gin = int16_grid(layer.input_scale, layer.input_zp)
        gout = int16_grid(layer.output_scale, layer.output_zp)
        lut = activation_lut16(op, gin.scale, 0, gout.scale)
        lut = [max(gout.qmin, min(gout.qmax, v)) for v in lut]
        p.append(f"        constexpr int16_t {nm}_lut16[513] = {{\n            "
                 + _rows(lut, 12, lambda v: f"{v:6d}") + "\n        };\n")
        body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                    f"            {dst}[j] = tinymind::qApplyLUT16({src}[j], model_detail::{nm}_lut16);\n"
                    f"        }}\n")
        return 0
    if op == "Softmax":
        mult, shift = softmax16_params(int16_grid(layer.input_scale, layer.input_zp).scale)
        rows = softmax_rows(layer)
        p.append(f"        typedef tinymind::QSoftmaxInt16<{rows}, {n // rows}> {nm}_type;\n")
        p.append(f"        constexpr {nm}_type {nm}_layer = {{{mult}, {shift}}};\n")
        body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        return 0
    if op == "Relu":
        body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                    f"            {dst}[j] = tinymind::qrelu<int16_t>({src}[j], 0);\n"
                    f"        }}\n")
        return 0
    raise ValueError(f"{layer.name}: no 16x8 code generation for {op}")


# ----------------------------------------------------------------------------
# Weight blobs: every trained constant in one byte image (cpp/qweightblob.hpp).
# ----------------------------------------------------------------------------

WEIGHT_BLOB_MAGIC = 0x42574D54          # "TMWB"
WEIGHT_BLOB_FORMAT_VERSION = 1
WEIGHT_BLOB_HEADER_SIZE = 32
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1

# Bytes per element of each field kind, and its ModelParams member.
#   i8v / u8v  int8 / uint8 array, read in place from the blob
#   i16a       int16 array, decoded into RAM (an SVDF's int16 time weights)
#   i32a       int32 array, decoded into RAM
#   rqa / rq   Requantizer<int32_t, int8_t> array / one, decoded and checked
#   i32 / i8   int32 / int8 scalar (four bytes), decoded and range-checked
#   f32        float, IEEE 754 bits
_BLOB_ELEMENT_BYTES = {"i8v": 1, "u8v": 1, "i16a": 2, "i32a": 4, "rqa": 12, "rq": 12, "i32": 4, "i8": 4, "f32": 4}


@dataclass
class BlobField:
    name: str
    kind: str
    count: int
    values: object
    lo: int = INT32_MIN
    hi: int = INT32_MAX


@dataclass
class BlobLayer:
    typedef: Optional[str]   # "typedef ... X_type;" or None
    fields: list             # BlobField, in blob order
    code: str                # forward code; @SRC@, @SRCB@ and @DST@ stand for the buffers
    weight_bytes: int = 0    # weight (or palette) bytes, as kModelWeightBytes counts them
    reset: str = ""          # a stateful layer's reset() code


def _rq_tuple(m, s, zp, qmin=-128, qmax=127) -> tuple:
    return (int(m), int(s), int(zp), int(qmin), int(qmax))


def _blob_layers(layers, palette_bits: Optional[int] = None, palette_per_channel: bool = True) -> list:
    """The ModelParams fields and forward code of each record, for a model
    whose trained values all live in a weight blob. The field list (kinds and
    counts, not names or values) is the architecture the blob's layout hash
    covers; emit_model_header(weights_blob=True) and weights_blob() both
    build it here, so a header and a blob agree by construction."""
    import numpy as np
    out = []
    for layer in layers:
        nm = ti.sanitize(layer.name)
        g = layer.geometry
        op = layer.op_type
        P = f"params.{nm}_"
        fields: list = []
        typedef = None
        wbytes = 0
        reset = ""

        def rq_values(count):
            if layer.per_channel:
                return [_rq_tuple(m, s, layer.output_zp, layer.act_min, layer.act_max)
                        for m, s in zip(layer.multipliers, layer.shifts)]
            return [_rq_tuple(layer.multipliers[0], layer.shifts[0], layer.output_zp,
                              layer.act_min, layer.act_max)] * count

        if op in ("Conv", "Dense", "DepthwiseConv", "AveragePool", "ConvTranspose"):
            palette_here = palette_bits is not None and op in ("Conv", "Dense", "DepthwiseConv")
            bias = "nullptr"
            if palette_here:
                stride = 1 << palette_bits
                pal = palettize_int8(layer.weight, palette_bits, palette_per_channel)
                packed = pack_palette_indices(pal.indices.reshape(-1).tolist(), palette_bits)
                tables = [list(t) + [0] * (stride - len(t)) for t in pal.tables]
                values = [v for t in tables for v in t]
                fields.append(BlobField(f"{nm}_indices", "u8v", len(packed), packed))
                fields.append(BlobField(f"{nm}_values", "i8v", len(values), values))
                weights = f"{{{P}indices, {P}values}}"
                wbytes = len(packed) + len(values)
            else:
                w = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_weights", "i8v", len(w), w))
                weights = f"{P}weights"
                wbytes = len(w)
            if layer.bias is not None:
                b = [int(v) for v in np.asarray(layer.bias).reshape(-1)]
                fields.append(BlobField(f"{nm}_biases", "i32a", len(b), b))
                bias = f"{P}biases"
            fields.append(BlobField(f"{nm}_input_zp", "i8", 1, int(layer.input_zp)))
            outs = g["NumOutputs"] if op == "Dense" else g["NumFilters"]
            pointwise = (op == "Conv" and _is_pointwise(layer)) or (op == "Dense" and layer.per_channel)
            one_rq = (not palette_here and not layer.per_channel and op in ("Conv", "Dense")
                      and not _is_general_conv(layer))
            if one_rq:
                fields.append(BlobField(f"{nm}_requantizer", "rq", 1, rq_values(1)))
                rq = f"{P}requantizer"
            else:
                fields.append(BlobField(f"{nm}_requantizers", "rqa", outs, rq_values(outs)))
                rq = f"{P}requantizers"
            if palette_here:
                tail = f"{palette_bits}, {'true' if palette_per_channel else 'false'}, {1 << palette_bits}"
                if op == "Dense":
                    typedef = (f"typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, {g['NumInputs']}, "
                               f"{g['NumOutputs']}, {tail}> {nm}_type;")
                elif op == "Conv":
                    typedef = (f"typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, {g['InputHeight']}, "
                               f"{g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, "
                               f"{g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                               f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, {tail}> {nm}_type;")
                else:
                    typedef = (f"typedef tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, "
                               f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                               f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                               f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, {tail}> {nm}_type;")
            elif _is_general_conv(layer):
                typedef = _general_conv_typedef(g, nm)
            elif op == "ConvTranspose":
                typedef = _conv_transpose_typedef(g, nm)
            elif pointwise:
                if op == "Dense":
                    dims = f"1, 1, {g['NumInputs']}, {g['NumOutputs']}"
                else:
                    dims = f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['NumFilters']}"
                kind = "QPointwiseConv2DPerChannel" if layer.per_channel else "QPointwiseConv2D"
                typedef = f"typedef tinymind::{kind}<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;"
            elif op == "Conv":
                dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                        f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                        f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
                kind = "QConv2DPerChannel" if layer.per_channel else "QConv2D"
                typedef = f"typedef tinymind::{kind}<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;"
            elif op == "Dense":
                typedef = (f"typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, "
                           f"{g['NumInputs']}, {g['NumOutputs']}> {nm}_type;")
            else:
                dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                        f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                        f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
                typedef = f"typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;"
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{weights}, {bias}, "
                    f"{P}input_zp, {rq}}};\n            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "MaxPool":
            typedef = (f"typedef tinymind::QMaxPool2D<int8_t, {g['InputHeight']}, {g['InputWidth']}, "
                       f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                       f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{}};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "AvgPool2D":
            if (g["KernelHeight"] == g["InputHeight"] and g["KernelWidth"] == g["InputWidth"]
                    and not _pool_pads(g)):
                typedef = (f"typedef tinymind::QGlobalAvgPool2D<int8_t, {_pool_accum(g, 8)}, {g['InputHeight']}, "
                           f"{g['InputWidth']}, {g['InputChannels']}> {nm}_type;")
            else:
                typedef = (f"typedef tinymind::QAvgPool2D<int8_t, {_pool_accum(g, 8)}, {g['InputHeight']}, "
                           f"{g['InputWidth']}, "
                           f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                           f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;")
            fields.append(BlobField(f"{nm}_qmin", "i8", 1, int(layer.act_min)))
            fields.append(BlobField(f"{nm}_qmax", "i8", 1, int(layer.act_max)))
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}qmin, {P}qmax}};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "Mean":
            area = g["InputHeight"] * g["InputWidth"]
            ch = g["InputChannels"]
            fields.append(BlobField(f"{nm}_input_zp", "i8", 1, int(layer.input_zp)))
            acc, mult, shift = _mean_arith(layer, 8)
            fields.append(BlobField(f"{nm}_requantizer", "rq", 1,
                                    [_rq_tuple(mult, shift, layer.output_zp, layer.act_min, layer.act_max)]))
            wide, rq = "", f"{P}requantizer"
            if acc == "int64_t":
                # The blob holds the int32_t form; the 64-bit one has the same fields.
                wide, rq = (f"            const tinymind::Requantizer<int64_t, int8_t> requantizer = {{\n"
                            f"                {rq}.multiplier, {rq}.shift,\n"
                            f"                {rq}.zero_point, {rq}.qmin, {rq}.qmax}};\n"), "requantizer"
            code = (f"        for (std::size_t c = 0; c < {ch}; ++c)\n        {{\n"
                    f"            {acc} sum = 0;\n"
                    f"            for (std::size_t j = 0; j < {area}; ++j)\n            {{\n"
                    f"                sum += static_cast<int32_t>(@SRC@[j * {ch} + c]) - {P}input_zp;\n"
                    f"            }}\n"
                    f"{wide}"
                    f"            @DST@[c] = {rq}.apply(sum);\n"
                    f"        }}\n")
        elif op == "Add":
            a = qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale)
            fields.append(BlobField(f"{nm}_a_zp", "i8", 1, int(layer.input_zp)))
            fields.append(BlobField(f"{nm}_b_zp", "i8", 1, int(layer.input_b_zp)))
            fields.append(BlobField(f"{nm}_left_shift", "i32", 1, int(a["left_shift"]), 0, 22))
            fields.append(BlobField(f"{nm}_a_multiplier", "i32", 1, int(a["input_a_multiplier"]), 0, INT32_MAX))
            fields.append(BlobField(f"{nm}_a_shift", "i32", 1, int(a["input_a_shift"]), -31, 31))
            fields.append(BlobField(f"{nm}_b_multiplier", "i32", 1, int(a["input_b_multiplier"]), 0, INT32_MAX))
            fields.append(BlobField(f"{nm}_b_shift", "i32", 1, int(a["input_b_shift"]), -31, 31))
            fields.append(BlobField(f"{nm}_requantizer", "rq", 1,
                                    [_rq_tuple(a["output_multiplier"], a["output_shift"], layer.output_zp,
                                               layer.act_min, layer.act_max)]))
            g = layer.geometry or {}
            b = "@SRCB@"
            if layer.weight is not None:
                vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_b", "i8v", len(vals), vals))
                b = f"{P}b"
            if "BroadcastSize" in g and (g["BroadcastSize"] != g["Size"] or layer.weight is not None):
                typedef = (f"typedef tinymind::QAddBroadcast<int8_t, int8_t, int8_t, @SIZE@, {g['BroadcastSize']}> "
                           f"{nm}_type;")
            else:
                typedef = f"typedef tinymind::QAdd<int8_t, int8_t, int8_t, @SIZE@> {nm}_type;"
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}a_zp, {P}b_zp, "
                    f"{P}left_shift, {P}a_multiplier, {P}a_shift, {P}b_multiplier, {P}b_shift, "
                    f"{P}requantizer}};\n            layer.forward(@SRC@, {b}, @DST@);\n        }}\n")
        elif op == "Softmax":
            mult, left, diff = softmax_params(layer.input_scale, layer.beta)
            fields.append(BlobField(f"{nm}_multiplier", "i32", 1, int(mult), 0, INT32_MAX))
            fields.append(BlobField(f"{nm}_left_shift", "i32", 1, int(left), 0, 31))
            fields.append(BlobField(f"{nm}_diff_min", "i32", 1, int(diff), INT32_MIN, 0))
            rows = softmax_rows(layer)
            typedef = (f"typedef tinymind::QSoftmaxFixedPoint1D<1, @SIZE@> {nm}_type;" if rows == 1 else
                       f"typedef tinymind::QSoftmaxFixedPoint1D<{rows}, @SIZE@ / {rows}u> {nm}_type;")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}multiplier, "
                    f"{P}left_shift, {P}diff_min}};\n            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "Mul":
            g = layer.geometry
            fields.append(BlobField(f"{nm}_a_zp", "i8", 1, int(layer.input_zp)))
            fields.append(BlobField(f"{nm}_b_zp", "i8", 1, int(layer.input_b_zp)))
            fields.append(BlobField(f"{nm}_requantizer", "rq", 1,
                                    [_rq_tuple(layer.multipliers[0], layer.shifts[0], layer.output_zp,
                                               layer.act_min, layer.act_max)]))
            b = "@SRCB@"
            if layer.weight is not None:
                vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_b", "i8v", len(vals), vals))
                b = f"{P}b"
            typedef = (f"typedef tinymind::QMulBroadcast<int8_t, int8_t, int8_t, {g['Size']}, "
                       f"{g['BroadcastSize']}> {nm}_type;")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}a_zp, {P}b_zp, "
                    f"{P}requantizer}};\n            layer.forward(@SRC@, {b}, @DST@);\n        }}\n")
        elif op == "Sub":
            a = qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale)
            fields.append(BlobField(f"{nm}_a_zp", "i8", 1, int(layer.input_zp)))
            fields.append(BlobField(f"{nm}_b_zp", "i8", 1, int(layer.input_b_zp)))
            fields.append(BlobField(f"{nm}_left_shift", "i32", 1, int(a["left_shift"]), 0, 22))
            fields.append(BlobField(f"{nm}_a_multiplier", "i32", 1, int(a["input_a_multiplier"]), 0, INT32_MAX))
            fields.append(BlobField(f"{nm}_a_shift", "i32", 1, int(a["input_a_shift"]), -31, 31))
            fields.append(BlobField(f"{nm}_b_multiplier", "i32", 1, int(a["input_b_multiplier"]), 0, INT32_MAX))
            fields.append(BlobField(f"{nm}_b_shift", "i32", 1, int(a["input_b_shift"]), -31, 31))
            fields.append(BlobField(f"{nm}_requantizer", "rq", 1,
                                    [_rq_tuple(a["output_multiplier"], a["output_shift"], layer.output_zp,
                                               layer.act_min, layer.act_max)]))
            b = "@SRCB@"
            if layer.weight is not None:
                vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_b", "i8v", len(vals), vals))
                b = f"{P}b"
            typedef = _sub_typedef(g, nm, "@SIZE@")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}a_zp, {P}b_zp, "
                    f"{P}left_shift, {P}a_multiplier, {P}a_shift, {P}b_multiplier, {P}b_shift, "
                    f"{P}requantizer}};\n            layer.forward(@SRC@, {b}, @DST@);\n        }}\n")
        elif op in ("Maximum", "Minimum"):
            b = "@SRCB@"
            if layer.weight is not None:
                vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_b", "i8v", len(vals), vals))
                b = f"{P}b"
            typedef = _minmax_typedef(layer, nm, "@SIZE@")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{}};\n"
                    f"            layer.forward(@SRC@, {b}, @DST@);\n        }}\n")
        elif op == "PRelu":
            vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
            fields.append(BlobField(f"{nm}_input_zp", "i8", 1, int(layer.input_zp)))
            fields.append(BlobField(f"{nm}_alpha_zp", "i8", 1, int(layer.input_b_zp)))
            fields.append(BlobField(f"{nm}_positive", "rq", 1,
                                    [_rq_tuple(layer.multipliers[0], layer.shifts[0], layer.output_zp, -128, 127)]))
            fields.append(BlobField(f"{nm}_negative", "rq", 1,
                                    [_rq_tuple(layer.multipliers[1], layer.shifts[1], layer.output_zp, -128, 127)]))
            fields.append(BlobField(f"{nm}_alpha", "i8v", len(vals), vals))
            typedef = f"typedef tinymind::QPRelu<int8_t, int8_t, @SIZE@, {g['BroadcastSize']}> {nm}_type;"
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}input_zp, {P}alpha_zp, "
                    f"{P}positive, {P}negative}};\n            layer.forward(@SRC@, {P}alpha, @DST@);\n        }}\n")
        elif op == "Pad":
            fields.append(BlobField(f"{nm}_pad_value", "i8", 1, int(g["PadValue"])))
            typedef = _pad_typedef(g, nm)
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}pad_value}};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op in ("ReduceMax", "ArgMax"):
            if op == "ReduceMax":
                typedef = (f"typedef tinymind::QReduceMax<int8_t, {g['Outer']}, {g['Reduce']}, {g['Inner']}> "
                           f"{nm}_type;")
            else:
                typedef = (f"typedef tinymind::QArgMax<int8_t, int8_t, {g['Outer']}, {g['Axis']}, {g['Inner']}> "
                           f"{nm}_type;")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{}};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op in ("Slice", "Transpose"):
            typedef = _layout_typedef(layer, nm)
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{}};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "BatchMatMul":
            g = layer.geometry
            fields.append(BlobField(f"{nm}_lhs_zp", "i8", 1, int(layer.input_zp)))
            fields.append(BlobField(f"{nm}_rhs_zp", "i8", 1, int(layer.input_b_zp)))
            fields.append(BlobField(f"{nm}_requantizer", "rq", 1,
                                    [_rq_tuple(layer.multipliers[0], layer.shifts[0], layer.output_zp,
                                               layer.act_min, layer.act_max)]))
            b = "@SRCB@"
            if layer.weight is not None:
                vals = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
                fields.append(BlobField(f"{nm}_rhs", "i8v", len(vals), vals))
                b = f"{P}rhs"
            typedef = _batch_matmul_typedef(g, nm)
            code = (f"        {{\n            const model_detail::{nm}_type layer = {{{P}lhs_zp, {P}rhs_zp, "
                    f"{P}requantizer}};\n            layer.forward(@SRC@, {b}, @DST@);\n        }}\n")
        elif op == "LSTMSequence":
            g = layer.geometry
            vals = _lstm_values(layer)
            n_in = 4 * g["NumHidden"] * g["NumInputs"]
            w = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
            fields.append(BlobField(f"{nm}_weights", "i8v", n_in, w[:n_in]))
            fields.append(BlobField(f"{nm}_recurrent", "i8v", len(w) - n_in, w[n_in:]))
            fields.append(BlobField(f"{nm}_biases", "i32a", 4 * g["NumHidden"], [int(b) for b in layer.bias]))
            wbytes = len(w)
            ranges = {"InputZeroPoint": (-128, 127), "HiddenZeroPoint": (-128, 127), "CellClip": (0, 32767),
                      "CellTanhMultiplier": (1, 32767), "CellTanhShift": (0, 30)}
            for key in ("InputZeroPoint", "HiddenZeroPoint", "InputMultipliers", "InputShifts",
                        "RecurrentMultipliers", "RecurrentShifts", "ForgetCellMultiplier", "ForgetCellShift",
                        "InputCellMultiplier", "InputCellShift", "CellTanhMultiplier", "CellTanhShift",
                        "OutputMultiplier", "OutputShift", "CellClip"):
                lo, hi = ranges.get(key, (0, INT32_MAX) if "Multiplier" in key else (-31, 31))
                for k, v in enumerate(vals[key] if isinstance(vals[key], list) else [vals[key]]):
                    suffix = f"_{k}" if isinstance(vals[key], list) else ""
                    fields.append(BlobField(f"{nm}_{key}{suffix}", "i32", 1, int(v), lo, hi))
            typedef = _lstm_typedef(g, nm)
            init = _lstm_init(layer, f"{P}weights", f"{P}recurrent", f"{P}biases",
                              lambda key, k: f"{P}{key}" + ("" if k is None else f"_{k}"))
            code = (f"        {{\n            const model_detail::{nm}_type layer = {init};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "SVDF":
            vals = _svdf_values(layer)
            w = [int(v) for v in np.asarray(layer.weight).reshape(-1)]
            tw = [int(v) for v in np.asarray(layer.time_weight).reshape(-1)]
            fields.append(BlobField(f"{nm}_weights", "i8v", len(w), w))
            fields.append(BlobField(f"{nm}_time", "i16a" if g["StateBits"] == 16 else "i8v", len(tw), tw))
            fields.append(BlobField(f"{nm}_biases", "i32a", len(layer.bias), [int(b) for b in layer.bias]))
            wbytes = len(w) + len(tw) * g["StateBits"] // 8
            state_range = (-32768, 32767) if g["StateBits"] == 16 else (-128, 127)
            for key in _SVDF_SCALARS:
                lo, hi = ((-128, 127) if key in ("InputZeroPoint", "OutputZeroPoint") else
                          state_range if key == "StateZeroPoint" else
                          (0, INT32_MAX) if "Multiplier" in key else (-31, 31))
                fields.append(BlobField(f"{nm}_{key}", "i32", 1, int(vals[key]), lo, hi))
            typedef = _svdf_typedef(g, nm)
            init = _svdf_init(f"{P}weights", f"{P}time", f"{P}biases", lambda key: f"{P}{key}")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {init};\n"
                    f"            layer.forward(@SRC@, state.{nm}, @DST@);\n        }}\n")
            reset = (f"        {{\n            const model_detail::{nm}_type layer = {init};\n"
                     f"            layer.reset(state.{nm});\n        }}\n")
        elif op in RESIZE_OPS:
            typedef, decls, init = _resize_decls(layer, nm)
            if decls:
                typedef += "\n" + decls.rstrip("\n")
            code = (f"        {{\n            const model_detail::{nm}_type layer = {init};\n"
                    f"            layer.forward(@SRC@, @DST@);\n        }}\n")
        elif op == "Concat":
            lines = []
            for k, (ctype, init, fs) in enumerate(_concat_slices(layer, nm)):
                fields.extend(fs)
                ini = "{}" if init is None else f"{{{P}{k}_input_zp, {P}{k}_requantizer}}"
                lines.append(f"            {{\n                const {ctype} slice = {ini};\n"
                             f"                slice.forward(@SRC{k}@, @DST@);\n            }}\n")
            code = "        {\n" + "".join(lines) + "        }\n"
        elif op in LUT_OPS:
            if layer.lut is not None:
                lut = [int(v) for v in layer.lut]
                if len(lut) != 256 or any(v < -128 or v > 127 for v in lut):
                    raise ValueError(f"{layer.name}: a lookup table needs 256 int8 entries")
            else:
                lut = activation_lut(op, layer.input_scale, layer.input_zp, layer.output_scale, layer.output_zp)
            fields.append(BlobField(f"{nm}_lut", "i8v", 256, lut))
            code = (f"        for (std::size_t j = 0; j < @SIZE@; ++j)\n        {{\n"
                    f"            @DST@[j] = tinymind::qApplyLUT(@SRC@[j], {P}lut);\n        }}\n")
        elif op == "Relu":
            fields.append(BlobField(f"{nm}_output_zp", "i8", 1, int(layer.output_zp)))
            code = (f"        for (std::size_t j = 0; j < @SIZE@; ++j)\n        {{\n"
                    f"            @DST@[j] = tinymind::qrelu<int8_t>(@SRC@[j], {P}output_zp);\n        }}\n")
        else:
            raise ValueError(f"{layer.name}: no weight-blob code generation for {op}")
        out.append(BlobLayer(typedef=typedef, fields=fields, code=code, weight_bytes=wbytes, reset=reset))
    return out


def _blob_model_fields(layers) -> list:
    """The model's input and output grids, which a retrained model may move."""
    out_layer = layers[-1]
    if out_layer.op_type == "Softmax":
        out_scale, out_zp = SOFTMAX_OUTPUT_SCALE, SOFTMAX_OUTPUT_ZERO_POINT
    else:
        out_scale, out_zp = out_layer.output_scale, out_layer.output_zp
    first = next(l for l in layers if -1 in l.sources)
    return [BlobField("input_scale", "f32", 1, _f32(first.input_scale)),
            BlobField("input_zero_point", "i32", 1, int(first.input_zp), -128, 127),
            BlobField("output_scale", "f32", 1, _f32(out_scale)),
            BlobField("output_zero_point", "i32", 1, int(out_zp), -128, 127)]


def _blob_offsets(fields) -> tuple:
    """Each field's offset in the payload (each at a multiple of 4) and the
    payload size."""
    offsets, at = [], 0
    for f in fields:
        offsets.append(at)
        at += _BLOB_ELEMENT_BYTES[f.kind] * f.count
        at = (at + 3) & ~3
    return offsets, at


def _blob_layout_hash(layers, blob_layers, model_fields) -> int:
    """FNV-1a over the architecture: each layer's kind and C++ type, and the
    kind and count of every field. Not the names or the values, so a model
    retrained (and re-exported, whatever its node names) with the same
    architecture binds into the same code."""
    parts = [f"tinymind-weight-blob-{WEIGHT_BLOB_FORMAT_VERSION}"]
    parts += [f"{f.kind}/{f.count}" for f in model_fields]
    for layer, bl in zip(layers, blob_layers):
        typedef = (bl.typedef or "").replace(f"{ti.sanitize(layer.name)}_type", "T")
        parts.append(f"{layer.op_type}|{typedef}|{tuple(layer.sources)}|"
                     + ";".join(f"{f.kind}/{f.count}" for f in bl.fields))
    h = 0x811C9DC5
    for byte in "\n".join(parts).encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


def _pack_field(f: BlobField) -> bytes:
    import struct
    vals = f.values if isinstance(f.values, (list, tuple)) else [f.values]
    if f.kind == "i8v":
        if any(not -128 <= int(v) <= 127 for v in vals):
            raise ValueError(f"{f.name}: an int8 array value is out of range")
        return bytes((int(v) & 0xFF) for v in vals)
    if f.kind == "u8v":
        return bytes(int(v) for v in vals)
    if f.kind == "i16a":
        if any(not -32768 <= int(v) <= 32767 for v in vals):
            raise ValueError(f"{f.name}: an int16 array value is out of range")
        return b"".join(struct.pack("<h", int(v)) for v in vals)
    if f.kind == "i32a":
        return b"".join(struct.pack("<i", int(v)) for v in vals)
    if f.kind in ("rq", "rqa"):
        out = []
        for m, sh, zp, qmin, qmax in vals:
            if m < 0 or not -31 <= sh <= 31 or qmin > qmax:
                raise ValueError(f"{f.name}: a requantizer bindWeights would refuse")
            out.append(struct.pack("<iibbbx", m, sh, zp, qmin, qmax))
        return b"".join(out)
    if f.kind in ("i32", "i8"):
        v = int(vals[0])
        lo, hi = (-128, 127) if f.kind == "i8" else (f.lo, f.hi)
        if not lo <= v <= hi:
            raise ValueError(f"{f.name}: {v} is outside [{lo}, {hi}]")
        return struct.pack("<i", v)
    if f.kind == "f32":
        return struct.pack("<f", float(vals[0]))
    raise ValueError(f"{f.name}: unknown field kind {f.kind}")


@dataclass
class WeightsBlob:
    data: bytes          # header + payload, ready to write or flash
    layout_hash: int
    payload_size: int
    model_version: int


def weights_blob(layers, palette_bits: Optional[int] = None, palette_per_channel: bool = True,
                 model_version: int = 0, layout_hash: Optional[int] = None) -> WeightsBlob:
    """The weight blob for these records: what a model.hpp generated with
    weights_blob=True (and the same palette options) binds. layout_hash, when
    given (a GeneratedModel's, or the kModelLayoutHash of the code on the
    device), must match these records' architecture, so that a retrained
    model's blob is checked against the code it is meant for before it is
    shipped. CRC-32 is zlib's."""
    import zlib
    blob_layers = _blob_layers(layers, palette_bits, palette_per_channel)
    model_fields = _blob_model_fields(layers)
    fields = model_fields + [f for bl in blob_layers for f in bl.fields]
    offsets, size = _blob_offsets(fields)
    payload = bytearray(size)
    for f, off in zip(fields, offsets):
        b = _pack_field(f)
        payload[off:off + len(b)] = b
    h = _blob_layout_hash(layers, blob_layers, model_fields)
    if layout_hash is not None and layout_hash != h:
        raise ValueError(f"layout hash {h:#010x} differs from the code's {layout_hash:#010x}: "
                         "these records are a different architecture (or palette options)")
    import struct
    head = struct.pack("<IHHIIIII", WEIGHT_BLOB_MAGIC, WEIGHT_BLOB_FORMAT_VERSION, WEIGHT_BLOB_HEADER_SIZE,
                       h, size, zlib.crc32(bytes(payload)), model_version & 0xFFFFFFFF, 0)
    head += struct.pack("<I", zlib.crc32(head))
    return WeightsBlob(data=head + bytes(payload), layout_hash=h, payload_size=size, model_version=model_version)


def weights_blob_for(layers, palette_bits, palette_per_channel):
    return weights_blob(layers, palette_bits, palette_per_channel)


_BLOB_MEMBER = {"i8v": "const int8_t* {n};", "u8v": "const uint8_t* {n};", "i16a": "int16_t {n}[{c}];",
                "i32a": "int32_t {n}[{c}];",
                "rqa": "tinymind::Requantizer<int32_t, int8_t> {n}[{c}];",
                "rq": "tinymind::Requantizer<int32_t, int8_t> {n};", "i32": "int32_t {n};", "i8": "int8_t {n};",
                "f32": "float {n};"}


def _blob_bind_line(f: BlobField, off: int) -> str:
    at = f"payload + {off}"
    if f.kind == "i8v":
        return f"        params.{f.name} = reinterpret_cast<const int8_t*>({at});\n"
    if f.kind == "u8v":
        return f"        params.{f.name} = {at};\n"
    if f.kind == "i16a":
        return f"        tinymind::weight_blob::readInt16s({at}, {f.count}, params.{f.name});\n"
    if f.kind == "i32a":
        return f"        tinymind::weight_blob::readInt32s({at}, {f.count}, params.{f.name});\n"
    if f.kind == "rqa":
        return f"        ok = tinymind::weight_blob::readRequantizers({at}, {f.count}, params.{f.name}) && ok;\n"
    if f.kind == "rq":
        return f"        ok = tinymind::weight_blob::readRequantizer({at}, params.{f.name}) && ok;\n"
    if f.kind == "i32":
        lo = "INT32_MIN" if f.lo == INT32_MIN else str(f.lo)
        hi = "INT32_MAX" if f.hi == INT32_MAX else str(f.hi)
        return f"        ok = tinymind::weight_blob::readInt32({at}, {lo}, {hi}, params.{f.name}) && ok;\n"
    if f.kind == "i8":
        return f"        ok = tinymind::weight_blob::readInt8({at}, params.{f.name}) && ok;\n"
    return f"        tinymind::weight_blob::readFloat({at}, params.{f.name});\n"


# ----------------------------------------------------------------------------
# On-device training (cpp/qtrain.hpp): a backward() through the last layers.
# ----------------------------------------------------------------------------

# Records backward() can pass deltas through, and those it can train.
TRAIN_WEIGHT_OPS = ("Dense", "Conv", "DepthwiseConv")
BACKWARD_OPS = TRAIN_WEIGHT_OPS + ("AveragePool", "MaxPool", "AvgPool2D", "Mean", "Relu", "Add")
TRAIN_VALUE_TYPES = ("float", "double", "qI.F (a signed QValue of 16 or 32 bits, e.g. q12.20)")


def train_format(value_type: str):
    """(fixed bits, fractional bits) of a "qI.F" train_value_type, or None for
    float and double. Raises ValueError for anything else."""
    if value_type in ("float", "double"):
        return None
    m = re.fullmatch(r"q(\d+)\.(\d+)", value_type)
    if m is None:
        raise ValueError(f"train_value_type must be float, double or qI.F (e.g. q12.20), not {value_type!r}")
    fixed, frac = int(m.group(1)), int(m.group(2))
    if fixed + frac not in (16, 32) or fixed < 2 or frac < 8:
        raise ValueError(f"train_value_type {value_type}: a qI.F type is 16 or 32 bits wide, with at least 2 "
                         "integer bits and 8 fractional ones (the softmax grid is 1/256)")
    return fixed, frac


@dataclass
class TrainPlan:
    first: int                 # the earliest layer backward() reaches (the earliest trained one)
    logits: int                # the layer whose output the caller's deltas are for
    specs: dict                # layer index -> (train biases, weight channels: None, "all" or a list)
    keep: frozenset            # tensors backward() reads, live to the end of the model
    delta_size: int            # ModelTrainValue elements of delta scratch
    path: tuple = ()           # the layers backward() runs, in the order it runs them
    delta_offsets: dict = field(default_factory=dict)   # tensor -> offset of its deltas in the scratch


def plan_training(layers, trainable: dict) -> TrainPlan:
    """Check a trainable= spec against the records and work out what
    backward() walks: every layer on a path from a trained layer to the
    logits (the model's output, or the input of a final Softmax), in reverse
    order. A tensor that several of those layers read (a residual block's
    input) takes the sum of their deltas.

    trainable maps a layer name (as in the records, or sanitized) to "bias"
    (its biases), "weights" (its biases and every weight) or a list of output
    channels (its biases and those channels' weights)."""
    if not trainable:
        raise ValueError("trainable names no layer")
    index = {}
    for i, layer in enumerate(layers):
        index[layer.name] = i
        index[ti.sanitize(layer.name)] = i
    specs = {}
    for name, what in trainable.items():
        if name not in index:
            raise ValueError(f"trainable: no layer named {name}")
        i = index[name]
        layer = layers[i]
        if layer.op_type not in TRAIN_WEIGHT_OPS or _is_general_conv(layer):
            raise ValueError(f"{layer.name}: only dense, convolution and depthwise layers train, not "
                             f"{'a dilated or grouped convolution' if _is_general_conv(layer) else layer.op_type}")
        channels = _train_channels(layer)
        if what == "bias":
            weights = None
        elif what == "weights":
            weights = "all"
        elif isinstance(what, (list, tuple)) and what:
            weights = sorted({int(c) for c in what})
            if weights[0] < 0 or weights[-1] >= channels:
                raise ValueError(f"{layer.name}: trainable channels must be in 0..{channels - 1}")
        else:
            raise ValueError(f"{layer.name}: trainable takes \"bias\", \"weights\" or a list of channels, "
                             f"not {what!r}")
        specs[i] = (True, weights)
    last = len(layers) - 1
    logits = last - 1 if layers[last].op_type == "Softmax" else last
    for later in layers[logits + 1:]:
        if later.op_type != "Softmax" or list(later.sources) != [logits]:
            raise ValueError(f"{later.name}: only a softmax may follow the logits")
    # The layers that depend on a trained layer, and those the logits depend on.
    downstream = set()
    for i, layer in enumerate(layers):
        if i in specs or any(j in downstream for j in layer.sources):
            downstream.add(i)
    upstream = {logits}
    for i in range(logits, -1, -1):
        if i in upstream:
            upstream.update(j for j in layers[i].sources if j >= 0)
    for i in specs:
        if i not in upstream:
            raise ValueError(f"{layers[i].name}: does not feed the logits, so training it changes nothing")
    path = sorted(downstream & upstream, reverse=True)
    for i in path:
        layer = layers[i]
        if layer.op_type not in BACKWARD_OPS or _is_general_conv(layer):
            raise ValueError(f"{layer.name}: backward() cannot pass deltas through {layer.op_type}; train only "
                             "layers after it")
        if layer.op_type == "Add" and (layer.weight is not None or len(layer.sources) != 2):
            raise ValueError(f"{layer.name}: backward() passes deltas through an Add of two tensors only, not a "
                             "constant operand")
    keep = set(path)
    for i in path:
        keep.update(j for j in layers[i].sources if j >= 0)
    return TrainPlan(first=min(path), logits=logits, specs=specs, keep=frozenset(keep), delta_size=0,
                     path=tuple(path))


def plan_deltas(layers, sizes: dict, train: TrainPlan) -> None:
    """Give each tensor on backward()'s path an offset in the delta scratch:
    live from the step of its first reader (backward() runs the path in
    reverse) to the step of the layer that wrote it, the logits from before
    the first step, at offset 0, where the caller writes them. Greedy by
    size, as the activation arena is planned."""
    for i in train.path:
        if layers[i].op_type == "Add" and any(sizes[j] != sizes[i] for j in layers[i].sources):
            raise ValueError(f"{layers[i].name}: backward() passes deltas through an Add of two equal-sized "
                             "tensors only, not a broadcast one")
    step = {i: k for k, i in enumerate(train.path)}
    on_path = set(train.path)
    live = {train.logits: (-1, step[train.logits])}
    for i in train.path:
        for j in layers[i].sources:
            if j in on_path:
                first, last = live.get(j, (step[i], step[j]))
                live[j] = (min(first, step[i]), step[j])
    others = [j for j in live if j != train.logits]
    # The bytes live at the busiest step: no plan is smaller.
    bound = max(sum(sizes[j] for j in live if live[j][0] <= t <= live[j][1]) for t in range(-1, len(train.path)))

    def place(order, from_top):
        offsets = {train.logits: 0}
        placed = [(0, sizes[train.logits], live[train.logits])]
        for j in order:
            lo, hi = live[j]
            busy = sorted((off, off + size) for off, size, (a, b) in placed if a <= hi and lo <= b)
            if from_top:
                # The highest gap under the bound that holds it.
                top, chosen = bound, None
                for start, end in reversed(busy):
                    if end <= top and top - end >= sizes[j]:
                        chosen = top - sizes[j]
                        break
                    top = min(top, start)
                if chosen is None:
                    if top < sizes[j]:
                        return None
                    chosen = top - sizes[j]
                offset = chosen
            else:
                offset = 0
                for start, end in busy:
                    if offset + sizes[j] <= start:
                        break
                    offset = max(offset, end)
            offsets[j] = offset
            placed.append((offset, sizes[j], live[j]))
        return offsets

    orders = [sorted(others, key=lambda j: (-sizes[j], j)), sorted(others, key=lambda j: (live[j][0], j))]
    best = None
    for order in orders:
        for from_top in (False, True):
            offsets = place(order, from_top)
            if offsets is None:
                continue
            size = max(off + sizes[j] for j, off in offsets.items())
            if best is None or size < best[0]:
                best = (size, offsets)
    train.delta_size, train.delta_offsets = best


def parse_train_args(items) -> dict:
    """The trainable= spec from command-line LAYER=WHAT items: WHAT is bias,
    weights, or a comma-separated list of output channels."""
    spec = {}
    for item in items:
        name, sep, what = item.partition("=")
        if not sep or not name or not what:
            raise ValueError(f"--train takes LAYER=WHAT, not {item!r}")
        if what in ("bias", "weights"):
            spec[name] = what
        else:
            try:
                spec[name] = [int(c) for c in what.split(",")]
            except ValueError:
                raise ValueError(f"--train {item}: WHAT is bias, weights or a list of channels") from None
    return spec


def _train_channels(layer) -> int:
    g = layer.geometry
    if layer.op_type == "Dense":
        return g["NumOutputs"]
    if layer.op_type == "Conv":
        return g["NumFilters"]
    return g["InputChannels"]


def _train_literal(value: float, value_type: str, what: str = "") -> str:
    """value as a ModelTrainValue constant. For a qI.F type it is the raw word,
    rounded to nearest; a value the format cannot hold, or (what given, a
    scale) one it would keep to fewer than 128 steps, is refused."""
    if value_type == "float":
        return f"{_f32(value)!r}f"
    fmt = train_format(value_type)
    if fmt is None:
        return repr(float(value))
    fixed, frac = fmt
    raw = int(round(value * (1 << frac)))
    if abs(raw) >= 1 << (fixed + frac - 1):
        raise ValueError(f"train_value_type {value_type} cannot hold {what or 'the constant'} {value!r}: "
                         "use more integer bits")
    if what and value != 0.0 and abs(raw) < 128:
        raise ValueError(f"train_value_type {value_type} keeps {what} {value!r} to {abs(raw)} steps: "
                         "use more fractional bits")
    return f"ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>({raw}))"


def _train_scales(p: list, layer, nm: str, value_type: str) -> None:
    """The QTrainScales of a weight layer on backward()'s path."""
    channels = _train_channels(layer)
    scales = list(layer.weight_scales) if layer.per_channel else [layer.weight_scales[0]] * channels
    input_what = layer.name + "'s input scale"
    ws = ", ".join(_train_literal(v, value_type, f"{layer.name}'s weight scale") for v in scales)
    iws = ", ".join(_train_literal(1.0 / v, value_type, f"{layer.name}'s inverse weight scale") for v in scales)
    p.append(f"        constexpr ModelTrainValue {nm}_train_weight_scales[{channels}] = {{{ws}}};\n")
    p.append(f"        constexpr ModelTrainValue {nm}_train_inverse_weight_scales[{channels}] = {{{iws}}};\n")
    p.append(f"        constexpr tinymind::QTrainScales<ModelTrainValue> {nm}_train_scales = {{"
             f"{_train_literal(layer.input_scale, value_type, input_what)}, "
             f"{_train_literal(1.0 / layer.input_scale, value_type, 'the inverse of ' + input_what)}, "
             f"{nm}_train_weight_scales, {nm}_train_inverse_weight_scales}};\n")


def _make_trainable(p: list, body: list, p_start: int, b_start: int, layer, nm: str, k: str, spec) -> None:
    """Turn a trained layer's constexpr layer object into one built in
    forward() over the ModelTrainable params."""
    decl = f"        constexpr {nm}_type {nm}_layer = {{"
    hits = [j for j in range(p_start, len(p)) if p[j].startswith(decl)]
    if len(hits) != 1:
        raise AssertionError(f"{layer.name}: no single layer object to make trainable")
    line = p.pop(hits[0])
    init = line[len(f"        constexpr {nm}_type {nm}_layer = "):].rstrip().rstrip(";")
    _, weights = spec
    if weights is not None:
        init = init.replace(f"{{{k}_Weights,", f"{{params.{nm}_weights,", 1)
    bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
    init = init.replace(f", {bias}, ", f", params.{nm}_biases, ", 1)
    init = init.replace(f"{nm}_requantizers", f"model_detail::{nm}_requantizers")
    call = f"        model_detail::{nm}_layer.forward("
    for j in range(b_start, len(body)):
        if body[j].startswith(call):
            body[j] = (f"        {{\n            const model_detail::{nm}_type {nm}_layer = {init};\n"
                       f"            {nm}_layer.forward(" + body[j][len(call):].rstrip("\n") + "\n        }\n")
            return
    raise AssertionError(f"{layer.name}: no forward() call to make trainable")


def _emit_training(p: list, layers, sizes: dict, train: TrainPlan, value_type: str) -> None:
    """ModelTrainable, initTrainable() and crossEntropyDeltas()."""
    last = len(layers) - 1
    p.append("\n    // Training (cpp/qtrain.hpp). The trained parameters live in a ModelTrainable in\n"
             "    // RAM, which forward() reads; initTrainable() fills it with the shipped values.\n"
             "    // After forward(), backward() takes the deltas (-dL/dz, in real units) of the\n"
             "    // logits, the output of layer kModelLogitLayer, in the first kModelLogitSize\n"
             "    // elements of deltas (kModelDeltaSize elements of caller-owned scratch), and\n"
             "    // takes one SGD step on every trained parameter. The arena and the input\n"
             "    // must be left as forward() left them.\n")
    p.append(f"    constexpr std::size_t kModelTrainFirstLayer = {train.first};\n")
    p.append(f"    constexpr std::size_t kModelLogitLayer      = {train.logits};\n")
    p.append(f"    constexpr std::size_t kModelLogitSize       = {sizes[train.logits]};\n")
    p.append(f"    constexpr std::size_t kModelDeltaSize       = {train.delta_size};\n\n")
    p.append("    struct ModelTrainable\n    {\n")
    trained_bytes = 0
    for i in sorted(train.specs):
        layer = layers[i]
        nm = ti.sanitize(layer.name)
        channels = _train_channels(layer)
        p.append(f"        int32_t {nm}_biases[{channels}];\n")
        trained_bytes += 4 * channels
        if train.specs[i][1] is not None:
            p.append(f"        int8_t {nm}_weights[{layer.weight.size}];\n")
            trained_bytes += int(layer.weight.size)
    p.append("    };\n\n")
    p.append("    inline void initTrainable(ModelTrainable& params)\n    {\n")
    for i in sorted(train.specs):
        layer = layers[i]
        nm = ti.sanitize(layer.name)
        k = f"k{nm}"
        channels = _train_channels(layer)
        if layer.bias is not None:
            p.append(f"        for (std::size_t c = 0; c < {channels}; ++c)\n        {{\n"
                     f"            params.{nm}_biases[c] = {k}_Biases[c];\n        }}\n")
        else:
            p.append(f"        for (std::size_t c = 0; c < {channels}; ++c)\n        {{\n"
                     f"            params.{nm}_biases[c] = 0;\n        }}\n")
        if train.specs[i][1] is not None:
            p.append(f"        for (std::size_t w = 0; w < {layer.weight.size}; ++w)\n        {{\n"
                     f"            params.{nm}_weights[w] = {k}_Weights[w];\n        }}\n")
    p.append("    }\n\n")
    if layers[last].op_type == "Softmax":
        beta = layers[last].beta
        p.append("    /**\n"
                 "     * The logits' deltas for softmax cross-entropy against class label, from the\n"
                 "     * model's softmax output: beta x (target - probability).\n"
                 "     */\n")
        p.append(f"    inline void crossEntropyDeltas(const int8_t* output, std::size_t label, ModelTrainValue* deltas)\n"
                 "    {\n"
                 f"        for (std::size_t k = 0; k < {sizes[last]}; ++k)\n        {{\n")
        fmt = train_format(value_type)
        if fmt is None:
            p.append(f"            const ModelTrainValue probability = static_cast<ModelTrainValue>(output[k] - "
                     f"({SOFTMAX_OUTPUT_ZERO_POINT})) * {_train_literal(SOFTMAX_OUTPUT_SCALE, value_type)};\n")
        else:
            # The softmax grid is 1/256: the probability's raw word is the
            # output's offset from its zero point, shifted to the format.
            p.append("            const ModelTrainValue probability(static_cast<ModelTrainValue::FullWidthFieldType>(\n"
                     f"                static_cast<int32_t>(output[k] - ({SOFTMAX_OUTPUT_ZERO_POINT})) * {1 << (fmt[1] - 8)}));\n")
        p.append(f"            const ModelTrainValue target = (k == label) ? {_train_literal(1.0, value_type)} : "
                 f"{_train_literal(0.0, value_type)};\n")
        if beta == 1.0:
            p.append("            deltas[k] = target - probability;\n")
        else:
            p.append(f"            deltas[k] = {_train_literal(beta, value_type)} * (target - probability);\n")
        p.append("        }\n    }\n\n")
    p.append(f"    constexpr std::size_t kModelTrainableBytes = {trained_bytes};\n\n")


def _emit_backward(p: list, layers, sizes: dict, train: TrainPlan, ptr) -> None:
    """backward(): from the logits' deltas down every layer on the path, in
    reverse order. Each tensor's deltas live at their planned offset in the
    scratch; a tensor that several layers read is written by the first of
    them to run and added to by the rest."""
    p.append("    /**\n"
             "     * One SGD step on every trained parameter, from deltas[0, kModelLogitSize): the\n"
             "     * logits' deltas, -dL/dz in real units (crossEntropyDeltas() writes them for a\n"
             "     * softmax model). Run it after forward() with the same params, input, output and\n"
             "     * arena, left as forward() left them. deltas is kModelDeltaSize elements of\n"
             "     * scratch and is overwritten.\n"
             "     */\n")
    p.append("    inline void backward(ModelTrainable& params, const int8_t* input, const int8_t* output, int8_t* arena,\n"
             "                         ModelTrainValue* deltas, const ModelTrainValue learningRate)\n    {\n"
             "        (void)params;\n        (void)input;\n        (void)output;\n        (void)arena;\n"
             "        (void)learningRate;\n")
    on_path = set(train.path)
    written = {train.logits}

    def at(j: int) -> str:
        offset = train.delta_offsets[j]
        return "deltas" if offset == 0 else f"(deltas + {offset})"

    def target(j: int):
        """The deltas of source j and whether they are added to."""
        accumulate = j in written
        written.add(j)
        return at(j), "true" if accumulate else "false"

    def copy_down(d: str, n: int, j: int) -> None:
        dst, accumulate = target(j)
        if accumulate == "true":
            p.append(f"        tinymind::qAddDeltas<ModelTrainValue>({d}, {n}, {dst});\n")
            return
        p.append(f"        for (std::size_t k = 0; k < {n}; ++k)\n        {{\n"
                 f"            {dst}[k] = {d}[k];\n        }}\n")

    for i in train.path:
        layer = layers[i]
        nm = ti.sanitize(layer.name)
        k = f"k{nm}"
        g = layer.geometry
        out = ptr(i)
        src = ptr(layer.sources[0])
        n = sizes[i]
        d = at(i)
        below = [j for j in layer.sources if j in on_path]
        reads = ", ".join("input" if j < 0 else ti.sanitize(layers[j].name) for j in layer.sources)
        p.append(f"        // [{i}] {layer.op_type} {nm} <- {reads}\n")
        if layer.op_type in TRAIN_WEIGHT_OPS or layer.op_type == "AveragePool":
            spec = train.specs.get(i)
            weights = (f"params.{nm}_weights" if spec is not None and spec[1] is not None else f"{k}_Weights")
            back = f"tinymind::QBackward<model_detail::{nm}_type, ModelTrainValue>"
            p.append(f"        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>({out}, {layer.act_min}, "
                     f"{layer.act_max}, {n}, {d});\n")
            if below:
                dst, accumulate = target(below[0])
                p.append(f"        {back}::inputDeltas({weights}, model_detail::{nm}_train_scales, {d}, {dst}, "
                         f"{accumulate});\n")
            if spec is not None:
                p.append(f"        {back}::updateBiases(params.{nm}_biases, model_detail::{nm}_train_scales, {d}, "
                         "learningRate);\n")
                if spec[1] is not None:
                    if spec[1] == "all":
                        chans, count = "nullptr", 0
                    else:
                        chans, count = f"model_detail::{nm}_train_channels", len(spec[1])
                    p.append(f"        {back}::updateWeights(params.{nm}_weights, {src}, {layer.input_zp}, "
                             f"model_detail::{nm}_train_scales, {d}, learningRate, {chans}, {count});\n")
        elif layer.op_type == "Relu":
            p.append(f"        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>({out}, {layer.output_zp}, 127, "
                     f"{n}, {d});\n")
            if below:
                copy_down(d, n, below[0])
        elif layer.op_type == "Add":
            # out = a + b in real units: each operand takes the masked deltas.
            p.append(f"        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>({out}, {layer.act_min}, "
                     f"{layer.act_max}, {n}, {d});\n")
            for j in below:
                copy_down(d, n, j)
        elif layer.op_type == "MaxPool":
            if below:
                dst, accumulate = target(below[0])
                p.append(f"        tinymind::QMaxPoolBackward<ModelTrainValue, {g['InputHeight']}, {g['InputWidth']}, "
                         f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                         f"{g['StrideW']}, {g.get('PadTop', 0)}, {g.get('PadBottom', 0)}, {g.get('PadLeft', 0)}, "
                         f"{g.get('PadRight', 0)}>::inputDeltas({src}, {out}, {d}, {dst}, {accumulate});\n")
        else:   # AvgPool2D, Mean
            if layer.op_type == "Mean":
                kh, kw, sh, sw, pads = g["InputHeight"], g["InputWidth"], 1, 1, (0, 0, 0, 0)
            else:
                kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
                pads = tuple(g.get(x, 0) for x in ("PadTop", "PadBottom", "PadLeft", "PadRight"))
            p.append(f"        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>({out}, {layer.act_min}, "
                     f"{layer.act_max}, {n}, {d});\n")
            if below:
                dst, accumulate = target(below[0])
                p.append(f"        tinymind::QAvgPoolBackward<ModelTrainValue, {g['InputHeight']}, {g['InputWidth']}, "
                         f"{g['InputChannels']}, {kh}, {kw}, {sh}, {sw}, {pads[0]}, {pads[1]}, {pads[2]}, "
                         f"{pads[3]}>::inputDeltas({d}, {dst}, {accumulate});\n")
    p.append("    }\n")


# Test-time adaptation (cpp/qtta.hpp): forwardAdapted() runs chosen layers on
# recalibrated requantizers and biases.

def plan_adaptation(layers, adapt) -> list:
    """Check an adapt= list of layer names (as in the records, or sanitized)
    and return the adapted layers' indices in model order. Only int8
    convolutions (1x1 ones included) and depthwise convolutions adapt: the
    layers whose folded BatchNorm the recalibration stands in for."""
    if not adapt:
        raise ValueError("adapt names no layer")
    by_name = {}
    for i, layer in enumerate(layers):
        by_name[layer.name] = i
        by_name[ti.sanitize(layer.name)] = i
    chosen = set()
    for name in adapt:
        if name not in by_name:
            raise ValueError(f"adapt: no layer named {name}")
        i = by_name[name]
        layer = layers[i]
        if layer.op_type not in ("Conv", "DepthwiseConv") or _is_general_conv(layer):
            raise ValueError(f"{layer.name}: only convolutions and depthwise convolutions adapt, not "
                             f"{layer.op_type}" + (" with dilation or groups" if _is_general_conv(layer) else ""))
        chosen.add(i)
    return sorted(chosen)


def _emit_adaptation(p: list, layers, adapted: list, chunks: list, step: int, act: str, out_param: str,
                     unused_arena: bool) -> None:
    """ModelCalibration, ModelAdaptationTargets, ModelAdaptation, calibrate(),
    initAdaptation() and forwardAdapted()."""
    names = [ti.sanitize(layers[i].name) for i in adapted]
    calibrated = list(chunks)
    adapted_chunks = list(chunks)
    for i, nm in zip(adapted, names):
        call = f"        model_detail::{nm}_layer.forward("
        lines = chunks[i].splitlines(keepends=True)
        hits = [j for j, line in enumerate(lines) if line.startswith(call)]
        if len(hits) != 1:
            raise AssertionError(f"{layers[i].name}: no single forward() call to adapt")
        line = lines[hits[0]]
        args = line[len(call):].rstrip().rstrip(";")[:-1]
        src = args.split(",")[0].strip()
        calibrated[i] = "".join(lines[:hits[0]] + [f"        calib.{nm}.observe(model_detail::{nm}_layer, {src});\n",
                                                    line] + lines[hits[0] + 1:])
        adapted_chunks[i] = "".join(
            lines[:hits[0]]
            + [f"        {{\n"
               f"            model_detail::{nm}_type {nm}_adapted = model_detail::{nm}_layer;\n"
               f"            if (observe)\n"
               f"            {{\n"
               f"                adapt.{nm}.observe({nm}_adapted, {src});\n"
               f"                adapt.{nm}.update();\n"
               f"            }}\n"
               f"            {nm}_adapted.requantizers = adapt.{nm}.requantizers;\n"
               f"            {nm}_adapted.biases = adapt.{nm}.biases;\n"
               f"            {nm}_adapted.forward({args});\n"
               f"        }}\n"]
            + lines[hits[0] + 1:])

    def members(kind: str) -> str:
        return "".join(f"        tinymind::{kind}<model_detail::{nm}_type, kModelAdaptPixelStep> {nm};\n"
                       for nm in names)

    p.append("\n    // Test-time adaptation (cpp/qtta.hpp). calibrate() runs the model on clean\n"
             "    // frames while measuring the adapted layers' per-channel accumulator\n"
             "    // statistics; calibrationTargets() copies them out. initAdaptation() starts\n"
             "    // a ModelAdaptation (in RAM) from such targets, and forwardAdapted() then\n"
             "    // runs the model with each adapted layer recalibrated toward them: a call\n"
             "    // that observes folds the frame into running statistics (EMA momentum\n"
             "    // 2^-momentumShift per observed frame) and updates the layer's\n"
             "    // requantizers and biases before it runs. forward() still runs the model\n"
             "    // as shipped.\n")
    p.append(f"    constexpr std::size_t kModelAdaptPixelStep  = {step};\n")
    p.append(f"    constexpr std::size_t kModelAdaptedLayers   = {len(adapted)};\n\n")
    p.append("    struct ModelAdaptationTargets\n    {\n"
             + "".join(f"        tinymind::QTTATargets<tinymind::detail::TTALayer<model_detail::{nm}_type>::Channels> "
                       f"{nm};\n" for nm in names)
             + "    };\n\n")
    p.append("    struct ModelCalibration\n    {\n" + members("QTTACalibrator") + "    };\n\n")
    p.append("    struct ModelAdaptation\n    {\n" + members("QTTAAdapter") + "    };\n\n")
    p.append("    /** Forget every frame calibrate() has seen. */\n"
             "    inline void resetCalibration(ModelCalibration& calib)\n    {\n"
             + "".join(f"        calib.{nm}.reset();\n" for nm in names) + "    }\n\n")
    p.append("    /** forward() on a clean frame, adding it to the adapted layers' targets. */\n"
             f"    inline void calibrate(ModelCalibration& calib, const {act}* input, {out_param}, {act}* arena)\n"
             "    {\n" + ("        (void)arena;\n" if unused_arena else "") + "".join(calibrated) + "    }\n\n")
    p.append("    /** The targets measured over every frame calibrate() has seen. */\n"
             "    inline void calibrationTargets(const ModelCalibration& calib, ModelAdaptationTargets& targets)\n"
             "    {\n" + "".join(f"        targets.{nm} = calib.{nm}.targets;\n" for nm in names) + "    }\n\n")
    p.append("    /**\n"
             "     * Start adapting from the shipped parameters, with the running statistics at\n"
             "     * targets, which must outlive adapt.\n"
             "     */\n"
             "    inline void initAdaptation(ModelAdaptation& adapt, const ModelAdaptationTargets& targets,\n"
             "                               uint32_t momentumShift)\n    {\n"
             + "".join(f"        adapt.{nm}.init(model_detail::{nm}_layer, targets.{nm}, momentumShift);\n"
                       for nm in names) + "    }\n\n")
    p.append("    /** Back to the shipped parameters, the running statistics back to the targets. */\n"
             "    inline void resetAdaptation(ModelAdaptation& adapt)\n    {\n"
             + "".join(f"        adapt.{nm}.reset();\n" for nm in names) + "    }\n\n")
    p.append("    /**\n"
             "     * forward() on the adapted parameters. With observe, each adapted layer\n"
             "     * first folds this frame into its running statistics and updates its\n"
             "     * parameters, which costs a scalar pass over every kModelAdaptPixelStep-th\n"
             "     * output pixel; without it the frame runs on the parameters as they are,\n"
             "     * at forward()'s cost, so observing one frame in N spreads that cost.\n"
             "     */\n"
             f"    inline void forwardAdapted(ModelAdaptation& adapt, const {act}* input, {out_param}, {act}* arena,\n"
             "                               bool observe = true)\n"
             "    {\n" + ("        (void)arena;\n" if unused_arena else "") + "".join(adapted_chunks) + "    }\n")


def largest_pad_band(layers, element_size: int) -> tuple:
    """(bytes, layer name) of the largest buffer of padded input rows that a
    convolution keeps on the stack, or (0, ""): KernelHeight rows, of one
    channel at a time in a depthwise layer."""
    best = (0, "")
    for layer in layers:
        g = layer.geometry
        if layer.op_type not in ("Conv", "DepthwiseConv") or not any(
                g.get(k, 0) for k in ("PadTop", "PadLeft", "PadBottom", "PadRight")):
            continue
        row = g["InputWidth"] + g["PadLeft"] + g["PadRight"]
        size = g["KernelHeight"] * row * (g["InputChannels"] if layer.op_type == "Conv" else 1) * element_size
        best = max(best, (size, ti.sanitize(layer.name)), key=lambda b: b[0])
    return best


def emit_model_header(path: str, namespace: str, layers, weights_header: str,
                      alignment: int = 4, in_place: bool = True, int4_dense: bool = False,
                      nested_namespace: Optional[str] = None, activation_bits: int = 8,
                      int4_conv: bool = False, generator: str = "tinymind_import_onnx",
                      streaming: bool = False, palette_bits: Optional[int] = None,
                      palette_per_channel: bool = True, weights_blob: bool = False,
                      trainable: Optional[dict] = None, train_value_type: str = "float",
                      adapt: Optional[list] = None, adapt_pixel_step: int = 1,
                      overlap=True, overlap_band_rows: int = 1, lut_palettes: bool = True,
                      uncertainty: bool = False, fomo: Optional[int] = None,
                      row_stream=False, reconstruction: bool = False, include_dir: str = "") -> GeneratedModel:
    """Write model.hpp for parsed records whose constants weights_header
    (written by emit_weights_header with the same namespace) holds.

    include_dir: the directory the library's headers are included from:
    "tinymind" writes `#include <tinymind/qdense.hpp>`, for a project that
    does not have cpp/ itself on its include path; "" (the default) writes
    `#include "qdense.hpp"`.

    overlap: let a convolution or pooling layer whose input dies with it
    write its output over that input, starting far enough below it that no
    output row lands on an input row the layer still reads
    (cpp/qoverlap.hpp, plan_memory). The arena never grows; the generated
    code static_asserts each overlap against QOverlap<Layer>.
    overlap="all": also depthwise and pointwise layers, which reread their
    input until they finish; a layer that then overlaps its input is run in
    bands of overlap_band_rows output rows (QBanded, cpp/qbanded.hpp), at a
    cost in speed and flash. Int8 models without training or adaptation.

    lut_palettes: run a record whose source stored its weights as a lookup
    table (weight_lut_bits, TFLite Micro's DECODE LUT compression) over
    palettized weights with that index width, so model.hpp keeps the
    source's compressed size (see layer_palettes). False stores the decoded
    int8 weights instead: more flash, but a palettized convolution reads its
    whole input once per filter and so never overlaps its input, which can
    cost arena. Without int8 activations and weights (activation_bits=16,
    int4), streaming, weights_blob, training or adaptation, records keep
    plain int8 weights either way.

    int4_dense: run every Dense record as a QDenseInt4 over packed,
    per-channel int4 weights (see requantize_int4()), stored in model.hpp; the
    int8 weights in weights_header then go unused.
    int4_conv: the same for every Conv record (1x1 ones included), as a
    QConv2DInt4, and every DepthwiseConv record, as a QDepthwiseConv2DInt4.
    Average pools keep their int8 form.
    palette_bits: run every Dense, Conv and DepthwiseConv record over
    palettized weights (qpalette.hpp): its int8 codes clustered to at most
    2^palette_bits values per output channel (palette_per_channel) or per
    tensor by palettize_int8(), stored as packed indices plus int8 value
    tables in model.hpp. The scales, biases and requantizers stay the int8
    model's, so a model whose weights already take that few values per
    channel computes exactly what the int8 model computes.
    weights_blob: keep no trained value in model.hpp. Every one (weights,
    biases, requantizers, zero points, the add and softmax parameters,
    activation tables, the model's input and output grids) is a ModelParams
    member that the generated bindWeights() fills from a weight blob
    (cpp/qweightblob.hpp; weights_blob() writes one, and the returned
    GeneratedModel's blob holds these records'). forward() and
    forwardLayer() then take the ModelParams first. weights_header is not
    included. A blob from a retrained model with the same architecture binds
    into the same code; one from a different architecture is refused.
    trainable: train these layers on the device (cpp/qtrain.hpp; see
    plan_training() for the spec): their biases, and the weights of every
    channel or of listed channels, live in a ModelTrainable in RAM that
    forward() takes first, and the generated backward() takes one SGD step
    on them from the logits' deltas, in train_value_type: "float", "double",
    or "qI.F" for a signed QValue of 16 or 32 bits (e.g. "q12.20"), which
    needs no floating point on the target at all. The tensors backward() reads stay live in the arena after
    forward(), so the arena grows. Int8 activations and weights only.
    adapt: names of convolution and depthwise layers to adapt at test time
    (cpp/qtta.hpp; see plan_adaptation()). model.hpp then also has
    calibrate(), which runs the model on clean frames while measuring those
    layers' per-channel accumulator statistics, initAdaptation(), and
    forwardAdapted(), which runs the model with each adapted layer
    recalibrated toward those statistics; forward() is unchanged. An adapted
    per-tensor convolution runs as its per-channel form (the same arithmetic,
    one requantizer per channel). adapt_pixel_step: the statistics read every
    adapt_pixel_step-th output pixel. Int8 activations and weights only.
    row_stream: run the first layers as one row-streamed stage
    (cpp/qrowband.hpp): each of their output rows is computed just before
    the next layer needs it, from a window of the rows that layer reads, so
    only the stage's last output exists in full and the large early
    activations of a vision model never do. The stage is a chain from the
    model's input of convolutions, depthwise layers and pools
    (row_stream_prefix). True picks the stage length that gives the smallest
    arena, or no stage when none is smaller; an integer N streams the first N
    layers. A stage layer recomputes nothing, but each row repeats the
    layer's per-row set-up, and the windows slide by copying rows, so it is
    slower. forwardLayer(0) runs the whole stage, and the hooks see the
    stage's inner outputs as nullptr. Int8 models without int4 convolutions,
    streaming, weight blobs, training, adaptation or an SVDF.
    uncertainty: also write modelUncertainty(output, predicted), the
    output's uncertainty score from cpp/quncertainty.hpp (larger is less
    certain): the largest probability turned around when the model ends in
    a softmax, the gap between the two largest outputs turned around
    otherwise. A model whose output is not a vector of at least two class
    scores (detection post-processing, an argmax) is refused.
    fomo: the output is a softmax over the classes of every cell of a
    [1, H, W, C] map (a FOMO model, class 0 the background); also write
    ModelFomoDecoder, cpp/qfomo.hpp's QFomoDecoder for that grid keeping at
    most fomo detections. Int8 only.
    reconstruction: the model is an autoencoder, whose output copies its
    input; also write modelReconstructionError(input, output), the root mean
    squared error between the two from cpp/qanomaly.hpp (larger is more
    anomalous), and the QReconstructionError it uses, kModelReconstruction
    (reconstruction_scores() computes the same scores on the host). The
    output must have the input's size and, where the records give them, its
    height, width and channels; a softmax, an argmax, detections, streaming
    and weights_blob are refused.
    nested_namespace: put the model inside namespace::nested_namespace, so
    several generated variants can share one weights header.
    activation_bits: 16 runs the model with int16 activations and its int8
    weights (TFLite's 16x8 scheme): every activation grid is widened to a
    symmetric int16 grid over the same real range (int16_grid()), weight
    layers take int64 biases and 64-bit requantizers (requantize_16x8()),
    Add uses TFLite's int16 parameters (left_shift 15), and Sigmoid / Tanh
    use 513-entry interpolated int16 tables. A Softmax (only the model's
    output may be one) becomes a QSoftmaxInt16, TFLite's int16 softmax,
    whose output grid is 2^-15 with zero point 0. The weights header is
    shared with the int8 model; the biases and requantizers live in model.hpp.

    Raises ValueError for a graph this generator cannot run as planned: a
    Relu whose input and output grids differ (no record carries the
    rescale) or a layer that reads a softmax's output (tinymind's softmax
    writes the 1/256 grid whatever the graph calibrated)."""
    if not layers:
        raise ValueError("no layers to generate")
    if activation_bits not in (8, 16):
        raise ValueError(f"activation_bits must be 8 or 16, not {activation_bits}")
    wide = activation_bits == 16
    act = "int16_t" if wide else "int8_t"
    elem = 2 if wide else 1
    if wide and (int4_dense or int4_conv):
        raise ValueError("int4 layers take int8 activations; int4_dense and int4_conv need activation_bits=8")
    if any(l.op_type == "ConvTranspose" for l in layers) and (wide or streaming):
        raise ValueError("a transposed convolution takes int8 activations; it excludes activation_bits=16 and "
                         "streaming")
    if any(_is_general_conv(l) for l in layers) and (wide or int4_conv or streaming or palette_bits is not None):
        raise ValueError("a dilated or grouped convolution (QConv2DGeneral) takes int8 activations and weights; "
                         "it excludes activation_bits=16, int4_conv, palette_bits and streaming")
    if any(l.op_type == "Softmax" and softmax_rows(l) > 1 for l in layers) and (
            streaming or trainable or adapt or uncertainty):
        raise ValueError("a softmax over more than one row (per-pixel class scores, as FOMO's) excludes "
                         "streaming, trainable, adapt and uncertainty, which read one vector of class scores")
    if weights_blob and (wide or int4_dense or int4_conv or streaming):
        raise ValueError("weights_blob covers int8 activations with int8 or palettized weights; it excludes "
                         "activation_bits=16, int4_dense, int4_conv and streaming")
    if palette_bits is not None:
        if not 1 <= palette_bits <= 7:
            raise ValueError(f"palette_bits must be 1 to 7, not {palette_bits}")
        if wide or int4_dense or int4_conv:
            raise ValueError("palettized layers take int8 activations and replace the int8 weights; "
                             "palette_bits excludes activation_bits=16, int4_dense and int4_conv")
    if wide and alignment % elem != 0:
        raise ValueError("int16 activations need an even arena alignment")
    native = any(l.activation_bits == 16 for l in layers)
    if native and not all(l.activation_bits == 16 for l in layers):
        raise ValueError("a model mixes int8 records with records of a 16x8 model")
    if native and not wide:
        raise ValueError("the records are a 16x8 model's (int16 activations); generate them with activation_bits=16")
    if native:
        for layer in layers:
            if layer.op_type not in ("Conv", "DepthwiseConv", "Dense", "MaxPool", "AvgPool2D", "Mean", "Add",
                                     "Softmax", "Sigmoid", "Tanh", "Relu"):
                raise ValueError(f"{layer.name}: no 16x8 code generation for {layer.op_type}")
    elif wide:
        for layer in layers:
            if (layer.op_type in ("AvgPool2D", "Mean") or layer.lut is not None or layer.beta != 1.0
                    or (layer.act_min, layer.act_max) != (-128, 127)):
                raise ValueError(f"{layer.name}: activation_bits=16 does not cover this record "
                                 "(a TFLite pool, mean, fixed-point activation table, softmax beta or "
                                 "fused-activation clamp)")
    for i, layer in enumerate(layers):
        if any(j >= i for j in layer.sources):
            raise ValueError(f"{layer.name}: reads a layer that runs after it")
    check_weighted_sums(layers)
    detection = layers[-1].op_type == "DetectionPostProcess"
    if any(l.op_type == "DetectionPostProcess" for l in layers[:-1]):
        raise ValueError("a detection post-processing step must be the model's last layer")
    if detection:
        if wide or streaming or weights_blob:
            raise ValueError("a detection post-processing step takes int8 heads and writes the caller's "
                             "QDetections; it excludes activation_bits=16, streaming and weights_blob")
        if alignment % 4 != 0:
            raise ValueError("a detection post-processing step keeps floats in the arena; the alignment must be "
                             "a multiple of 4")
    train = None
    if trainable is not None:
        if wide or int4_dense or int4_conv or palette_bits is not None or streaming or weights_blob or detection:
            raise ValueError("trainable covers int8 activations and weights; it excludes activation_bits=16, "
                             "int4_dense, int4_conv, palette_bits, streaming, weights_blob and detection")
        train_format(train_value_type)
        train = plan_training(layers, trainable)
    stateful = [l for l in layers if l.op_type == "SVDF"]
    adapted = []
    if adapt is not None:
        if (wide or int4_dense or int4_conv or palette_bits is not None or streaming or weights_blob
                or trainable is not None or detection or stateful):
            raise ValueError("adapt covers int8 activations and weights; it excludes activation_bits=16, "
                             "int4_dense, int4_conv, palette_bits, streaming, weights_blob, trainable, "
                             "detection and an SVDF")
        adapted = plan_adaptation(layers, adapt)
    if stateful and (wide or streaming or trainable is not None or detection):
        raise ValueError(f"{stateful[0].name}: an SVDF keeps a state between calls; it takes int8 activations "
                         "and excludes activation_bits=16, streaming, trainable and detection")
    stream = None
    if streaming:
        if wide or int4_dense or int4_conv or palette_bits is not None:
            raise ValueError("streaming covers int8 activations with int8 weights")
        layers, stream = plan_stream(layers, alignment)
    palettes = layer_palettes(layers, palette_bits, palette_per_channel,
                              lut_ok=not (wide or int4_dense or int4_conv or streaming or weights_blob
                                          or trainable is not None or adapt is not None or not lut_palettes))

    in_size = None
    for layer in layers:
        if -1 in layer.sources and input_size(layer) is not None:
            in_size = input_size(layer)
            break
    if in_size is None:
        raise ValueError("no layer that reads the model's input gives its size")
    if stream is not None:
        in_size = stream.frame_size[-1]

    sizes = {-1: in_size}
    for i, layer in enumerate(layers):
        sizes[i] = output_size(layer, sizes)
        if layer.op_type == "Softmax":
            for k, later in enumerate(layers[i + 1:], start=i + 1):
                if i in later.sources:
                    raise ValueError(f"{later.name}: reads softmax {layer.name}'s output; tinymind's softmax "
                                     "writes a fixed grid (1/256, or 2^-15 at 16 bits), so only the model's "
                                     "output may be a softmax")
        if layer.op_type == "Relu" and (_f32(layer.input_scale) != _f32(layer.output_scale)
                                        or layer.input_zp != layer.output_zp):
            raise ValueError(f"{layer.name}: a Relu whose output grid differs from its input's "
                             "needs a rescale no record carries")

    det_scratch = detection_scratch_bytes(layers[-1]) if detection else 0
    if overlap not in (True, False, "all"):
        raise ValueError(f"overlap must be True, False or 'all', not {overlap!r}")
    if overlap_band_rows < 1:
        raise ValueError("overlap_band_rows must be at least 1")
    overlaps = {}
    banded = {}   # layer -> rows per band, for the depthwise and pointwise layers run as QBanded
    if overlap and stream is None:
        for i, layer in enumerate(layers[:-1]):
            if layer.op_type == "Conv" and (int4_conv or i in palettes):
                continue
            d = overlap_displacement(layer, elem)
            if d is None and overlap == "all" and activation_bits == 8 and not int4_conv \
                    and i not in palettes and train is None and i not in adapted:
                d = overlap_displacement(layer, elem, overlap_band_rows)
                if d is not None:
                    banded[i] = overlap_band_rows
            if d is not None:
                overlaps[i] = d
    def make_plan(stage: int):
        planned, live = plan_row_stream(layers, {j: v * elem for j, v in sizes.items()}, stage, elem)
        ov = {i: d for i, d in overlaps.items() if i >= stage}
        return plan_memory(layers, planned, alignment=alignment, in_place=in_place,
                           skip=frozenset(stream.history) if stream is not None else frozenset(),
                           last_scratch=det_scratch, keep=train.keep if train is not None else frozenset(),
                           overlap=ov, live_until=live), ov

    if row_stream is not True and row_stream is not False and \
            not (isinstance(row_stream, int) and row_stream >= 2):
        raise ValueError(f"row_stream must be True, False or a layer count of at least 2, not {row_stream!r}")
    stage = 0
    plan, plan_overlaps = make_plan(0)
    if row_stream is not False:
        if wide or int4_conv or weights_blob or train is not None or adapted or stream is not None or stateful:
            raise ValueError("row_stream covers int8 models without int4 convolutions, streaming, weights_blob, "
                             "trainable, adapt or an SVDF")
        limit = row_stream_prefix(layers, frozenset(palettes))
        if row_stream is True:
            for n_stage in range(2, limit + 1):
                candidate = make_plan(n_stage)
                if candidate[0].arena_size < plan.arena_size:
                    stage, (plan, plan_overlaps) = n_stage, candidate
        elif row_stream > limit:
            raise ValueError(f"row_stream={row_stream}: only the first {limit} layers form a chain of "
                             "convolutions, depthwise layers and pools that a stage can stream")
        else:
            stage = row_stream
            plan, plan_overlaps = make_plan(stage)
    overlaps = plan_overlaps
    banded = {i: rows for i, rows in banded.items() if i >= stage}
    row_windows = {j: row_stream_window_rows(layers[j + 1]) for j in range(stage - 1)}
    check_plan(plan, layers, overlaps)
    # The layers whose output shares bytes with their input: (layer, input,
    # bytes from the output's start to the input's).
    overlapped = []
    for i in sorted(overlaps):
        j = layers[i].sources[0]
        if i in plan.offsets and j in plan.offsets:
            gap = plan.offsets[j] - plan.offsets[i]
            if 0 <= gap < sizes[i] * elem:
                overlapped.append((i, j, gap))
    # Band only the layers that overlap: banding costs speed and flash.
    banded = {i: banded[i] for i, _, _ in overlapped if i in banded}
    if train is not None:
        plan_deltas(layers, sizes, train)
    if adapt_pixel_step < 1:
        raise ValueError("adapt_pixel_step must be at least 1")
    for i in adapted:
        pixels = sizes[i] // layers[i].geometry["NumFilters"]
        if (pixels + adapt_pixel_step - 1) // adapt_pixel_step < 2:
            raise ValueError(f"{layers[i].name}: adaptation needs at least two sampled output pixels "
                             f"({pixels} pixels, adapt_pixel_step {adapt_pixel_step}); one has no variance")

    last = len(layers) - 1
    out_layer = layers[last]
    if out_layer.op_type == "Softmax":
        out_scale, out_zp = SOFTMAX_OUTPUT_SCALE, SOFTMAX_OUTPUT_ZERO_POINT
    else:
        out_scale, out_zp = out_layer.output_scale, out_layer.output_zp
    first_reader = next(l for l in layers if -1 in l.sources)
    in_scale, in_zp = first_reader.input_scale, first_reader.input_zp
    if wide and native:
        if out_layer.op_type == "Softmax":
            out_scale, out_zp = SOFTMAX16_OUTPUT_SCALE, 0
    elif wide:
        in_scale, in_zp = int16_grid(in_scale, in_zp).scale, 0
        if out_layer.op_type == "Softmax":
            out_scale, out_zp = SOFTMAX16_OUTPUT_SCALE, 0
        else:
            out_scale, out_zp = int16_grid(out_scale, out_zp).scale, 0

    ops = sorted({l.op_type for l in layers})
    includes = ["qaffine.hpp"]
    for op, hdr in (("Conv", "qconv2d.hpp"), ("Dense", "qdense.hpp"), ("DepthwiseConv", "qdepthwiseconv2d.hpp"),
                    ("AveragePool", "qdepthwiseconv2d.hpp"), ("MaxPool", "qpool2d.hpp"),
                    ("AvgPool2D", "qpool2d.hpp"), ("Add", "qadd.hpp"),
                    ("Softmax", "qsoftmax_fixedpoint.hpp"), ("Relu", "qactivations.hpp"),
                    ("Sigmoid", "qactivations.hpp"), ("Tanh", "qactivations.hpp"),
                    ("HardSwish", "qactivations.hpp"), ("HardSigmoid", "qactivations.hpp"),
                    ("Gelu", "qactivations.hpp"), ("Elu", "qactivations.hpp"),
                    ("Mul", "qmul.hpp"), ("Concat", "qconcat.hpp"), ("Sub", "qadd.hpp"),
                    ("Maximum", "qminmax.hpp"), ("Minimum", "qminmax.hpp"), ("ReduceMax", "qminmax.hpp"),
                    ("ArgMax", "qminmax.hpp"), ("PRelu", "qprelu.hpp"), ("Pad", "qpad.hpp"),
                    ("LeakyRelu", "qactivations.hpp"), ("Lookup", "qactivations.hpp"),
                    ("ResizeNearest", "qresize.hpp"),
                    ("ResizeBilinear", "qresize.hpp"),
                    ("Slice", "qlayout.hpp"), ("Transpose", "qlayout.hpp"), ("BatchMatMul", "qbatchmatmul.hpp"),
                    ("LSTMSequence", "qlstmsequence.hpp"), ("SVDF", "qsvdf.hpp")):
        if op in ops and hdr not in includes:
            includes.append(hdr)
    if any(l.op_type == "Dense" and l.per_channel for l in layers) and "qconv2d.hpp" not in includes:
        includes.append("qconv2d.hpp")
    if not wide and any((l.op_type == "Conv" and not int4_conv and _is_pointwise(l))
                        or (l.op_type == "Dense" and l.per_channel and not int4_dense) for l in layers):
        includes.append("qpointwiseconv2d.hpp")
    if (int4_dense and "Dense" in ops) or (int4_conv and ({"Conv", "DepthwiseConv"} & set(ops))):
        includes.append("qint4.hpp")
    if palettes:
        includes.append("qpalette.hpp")
    if any(_is_general_conv(l) for l in layers):
        includes.append("qconvgeneral.hpp")
    if "ConvTranspose" in ops:
        includes.append("qconvtranspose2d.hpp")
    if weights_blob:
        includes.append("qweightblob.hpp")
    if detection:
        includes.append("qdetection.hpp")
    if train is not None:
        if train_format(train_value_type) is not None:
            includes.append("qformat.hpp")
        includes.append("qtrain.hpp")
    if adapted:
        includes.append("qtta.hpp")
    if uncertainty:
        if detection or layers[last].op_type == "ArgMax" or sizes[last] < 2:
            raise ValueError(f"{layers[last].name}: uncertainty= needs an output of at least two class scores, "
                             f"not a {layers[last].op_type} with {sizes[last]} value(s)")
        includes.append("quncertainty.hpp")
    if fomo is not None:
        out = layers[last]
        g = out.geometry or {}
        if out.op_type != "Softmax" or "Height" not in g or wide:
            raise ValueError(f"{out.name}: fomo= needs an int8 model whose output is a softmax over the classes "
                             f"of every cell of a [1, H, W, C] map, not a {out.op_type}")
        fomo_grid = (int(g["Height"]), int(g["Width"]), sizes[last] // softmax_rows(out))
        if fomo_grid[2] < 2 or fomo < 1:
            raise ValueError(f"{out.name}: fomo= needs at least two classes (background first) and fomo >= 1")
        includes.append("qfomo.hpp")
    recon = None
    if reconstruction:
        out = layers[last]
        if detection or out.op_type in ("Softmax", "ArgMax"):
            raise ValueError(f"{out.name}: reconstruction= needs an autoencoder, whose output copies its input, "
                             f"not a model that ends in a {out.op_type}")
        if streaming or weights_blob:
            raise ValueError("reconstruction compares a whole input with a whole output on grids known when the "
                             "code is generated; it excludes streaming and weights_blob")
        in_map, out_map = _reconstruction_maps(layers)
        if sizes[last] != in_size or (in_map and out_map and tuple(in_map) != tuple(out_map)):
            raise ValueError(f"{out.name}: reconstruction= needs an output of the input's shape, not "
                             f"{out_map or sizes[last]} for an input of {in_map or in_size}")
        recon = (reconstruction_multiplier(in_scale, out_scale), int(in_zp), int(out_zp))
        includes.append("qanomaly.hpp")
    if overlapped:
        includes.append("qoverlap.hpp")
    if banded:
        includes.append("qbanded.hpp")
    if stage:
        includes.append("qrowband.hpp")

    p: list[str] = []
    p.append(ti.copyright_block(f"{generator} (model code generation)"))
    p.append("\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n"
             + ("#include <new>\n" if detection else "") + "\n")
    for hdr in includes:
        p.append(ti.library_include(hdr, include_dir) + "\n")
    if weights_blob:
        p.append("\n")
    else:
        p.append(f'#include "{weights_header}"\n\n')
    p.append("#if !TINYMIND_ENABLE_QUANTIZATION\n"
             "#error \"a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1\"\n"
             "#endif\n\n")
    if weights_blob:
        fixed = [layer.name for layer in layers if layer.lut_single is not None or (
            layer.op_type == "Softmax" and layer.activation_bits == 8
            and softmax_params(layer.input_scale, layer.beta)
            != softmax_params(layer.input_scale, layer.beta, single=True))]
        if fixed:
            # A blob holds one set of constants, those of the default.
            p.append("#if TINYMIND_SINGLE_ROUNDING\n"
                     f"#error \"this model's weight blob holds constants for double rounding ({ti.sanitize(fixed[0])}): "
                     "generate it without a blob, or build with TINYMIND_SINGLE_ROUNDING=0\"\n"
                     "#endif\n\n")

    p.append(f"namespace {namespace} {{\n")
    if nested_namespace:
        p.append(f"namespace {nested_namespace} {{\n")
    p.append(f"    // Model interface. input and output are caller-owned {act} buffers in\n"
             "    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,\n"
             "    // aligned to kModelArenaAlignment, overlapping neither of them.\n")
    band, name = largest_pad_band(layers, int(act == "int16_t") + 1)
    p.append("    // forward() also uses the stack, which kModelArenaSize does not count"
             + (f":\n    // the padded rows of {name} alone take {band} bytes of it." if band else ".") +
             " Measure it with\n    // -fstack-usage before you size a task's stack.\n")
    p.append(f"    typedef {act} ModelActivationType;\n")
    if train is not None:
        fmt = train_format(train_value_type)
        if fmt is None:
            p.append(f"    typedef {train_value_type} ModelTrainValue;\n")
        else:
            # Products round to nearest: a floor biases every small delta down.
            p.append(f"    typedef tinymind::QValue<{fmt[0]}, {fmt[1]}, true, tinymind::RoundUpPolicy> ModelTrainValue;\n")
    p.append(f"    constexpr std::size_t kModelInputSize      = {in_size};\n")
    if detection:
        dg = layers[-1].geometry
        p.append("    // The model ends in detection post-processing (TFLite_Detection_PostProcess):\n"
                 "    // forward() fills a ModelDetections, at most kModelMaxDetections boxes\n"
                 "    // (ymin, xmin, ymax, xmax), classes and scores in score order, count valid.\n")
        p.append(f"    typedef tinymind::QDetections<{dg['MaxDetections']}> ModelDetections;\n")
        p.append(f"    constexpr std::size_t kModelMaxDetections  = {dg['MaxDetections']};\n")
        p.append(f"    constexpr std::size_t kModelNumClasses     = {dg['NumClasses']};\n")
        p.append(f"    constexpr std::size_t kModelNumAnchors     = {dg['NumBoxes']};\n")
        p.append(f"    constexpr std::size_t kModelOutputSize     = {dg['MaxDetections']};\n")
    else:
        p.append(f"    constexpr std::size_t kModelOutputSize     = {sizes[last]};\n")
    p.append(f"    constexpr std::size_t kModelArenaSize      = {plan.arena_size};\n")
    p.append(f"    constexpr std::size_t kModelArenaAlignment = {alignment};\n")
    if weights_blob:
        p.append("    // The input and output grids are the bound blob's: ModelParams::input_scale,\n"
                 "    // input_zero_point, output_scale and output_zero_point.\n\n")
    else:
        p.append(f"    constexpr float   kModelInputScale      = {_f32(in_scale)!r}f;\n")
        p.append(f"    constexpr int32_t kModelInputZeroPoint  = {in_zp};\n")
        if detection:
            p.append("\n")
        else:
            p.append(f"    constexpr float   kModelOutputScale     = {_f32(out_scale)!r}f;\n")
            p.append(f"    constexpr int32_t kModelOutputZeroPoint = {out_zp};\n\n")

    p.append(f"    // Memory plan: {len(plan.buffers)} arena buffers in {plan.arena_size} bytes "
             f"(unshared: {plan.unshared_size}; busiest layer: {plan.lower_bound}).\n")
    p.append("    //   offset    bytes  live      outputs\n")
    for buf in sorted(plan.buffers, key=lambda b: (b.offset, b.first)):
        names = ", ".join(ti.sanitize(layers[i].name) for i in buf.layers)
        p.append(f"    //   {buf.offset:6d}  {buf.size:7d}  {buf.first:3d}-{buf.last:<3d}  {names}\n")
    p.append(f"    constexpr std::size_t kModelUnsharedSize   = {plan.unshared_size};\n")
    p.append(f"    constexpr std::size_t kModelPeakLiveSize   = {plan.lower_bound};\n")
    p.append(f"    constexpr std::size_t kModelLayerCount     = {len(layers)};\n")
    p.append(f"    constexpr std::size_t kModelBufferCount    = {len(plan.buffers)};\n")
    names = ", ".join(f'"{ti.sanitize(l.name)}"' for l in layers)
    p.append(f"    constexpr const char* kModelLayerNames[{len(layers)}] = {{{names}}};\n")

    def grid(i: int) -> tuple:
        layer = layers[i]
        if layer.op_type == "Softmax":
            return ((SOFTMAX16_OUTPUT_SCALE, 0) if wide else (SOFTMAX_OUTPUT_SCALE, SOFTMAX_OUTPUT_ZERO_POINT))
        if wide and native:
            return (layer.output_scale, 0)
        if wide:
            return (int16_grid(layer.output_scale, layer.output_zp).scale, 0)
        return (layer.output_scale, layer.output_zp)

    grids = [grid(i) for i in range(len(layers))]
    p.append(f"    constexpr std::size_t kModelLayerOutputSize[{len(layers)}] = "
             f"{{{', '.join(str(sizes[i]) for i in range(len(layers)))}}};\n")
    if not weights_blob:
        p.append(f"    constexpr float kModelLayerOutputScale[{len(layers)}] = "
                 f"{{{', '.join(f'{_f32(sc)!r}f' for sc, _ in grids)}}};\n")
        p.append(f"    constexpr int32_t kModelLayerOutputZeroPoint[{len(layers)}] = "
                 f"{{{', '.join(str(int(zp)) for _, zp in grids)}}};\n")
    input_last = max(i for i, l in enumerate(layers) if -1 in l.sources)
    p.append(f"    constexpr std::size_t kModelInputLastReader = {input_last}; "
             "// the last layer that reads the input\n")
    if stage:
        p.append(f"    // Layers 0 to {stage - 1} run as one row-streamed stage (cpp/qrowband.hpp): their\n"
                 "    // outputs before the last live in windows of a few rows.\n"
                 f"    constexpr std::size_t kModelRowStreamLayers = {stage};\n")
    if stream is not None:
        p.append("    // Streaming: each step() takes one input frame; the time axis is "
                 f"{'H' if stream.time_axis == 'H' else 'W'} of the\n"
                 f"    // whole-window model, whose input spans {stream.frames[-1]} frames.\n")
        p.append(f"    constexpr std::size_t kModelWindowFrames     = {stream.frames[-1]};\n")
        p.append(f"    constexpr std::size_t kModelReceptiveFrames  = {stream.receptive_frames};\n")
        p.append(f"    constexpr std::size_t kModelStateSize        = {stream.state_size};\n")
        p.append(f"    constexpr std::size_t kModelStateAlignment   = {alignment};\n")
        p.append("    // State layout: one history per tensor a layer reads several frames of.\n")
        for j in sorted(stream.history):
            nmj = "input" if j < 0 else ti.sanitize(layers[j].name)
            p.append(f"    //   {stream.state_offset[j]:6d}  {stream.history[j]:3d} frames x "
                     f"{stream.frame_size[j]:5d}  {nmj}\n")
    if plan.buffers:
        p.append("    struct ModelBuffer\n    {\n        std::size_t offset;\n        std::size_t size;\n"
                 "        std::size_t first_layer;\n        std::size_t last_layer;\n"
                 "        const char* outputs; // the layers whose output lives here, in order\n    };\n")
        rows = ",\n        ".join(
            f"{{{b.offset}, {b.size}, {b.first}, {b.last}, "
            f"\"{' + '.join(ti.sanitize(layers[i].name) for i in b.layers)}\"}}"
            for b in sorted(plan.buffers, key=lambda b: (b.offset, b.first)))
        p.append(f"    constexpr ModelBuffer kModelBuffers[{len(plan.buffers)}] = {{\n        {rows}\n    }};\n")
    if stateful:
        p.append("\n    /**\n"
                 "     * What the model keeps between calls, as TFLite Micro keeps its\n"
                 "     * variable tensors between Invoke() calls: each SVDF layer's history\n"
                 "     * of its last MemorySize values per filter, oldest first. Owned by\n"
                 "     * the caller; reset() it before the first frame, and again to start\n"
                 "     * a new stream.\n"
                 "     */\n    struct ModelState\n    {\n")
        for l in stateful:
            g = l.geometry
            st = "int16_t" if g["StateBits"] == 16 else "int8_t"
            p.append(f"        {st} {ti.sanitize(l.name)}[{g['NumUnits'] * g['Rank'] * g['MemorySize']}];\n")
        p.append("    };\n")
    p.append("\n    namespace model_detail {\n")

    body: list[str] = []
    resets: list[str] = []
    weight_bytes = 0
    int4_records: dict = {}
    palette_records: dict = {}
    blob_layers = _blob_layers(layers, palette_bits, palette_per_channel) if weights_blob else None

    def ptr(j: int, reader: Optional[int] = None) -> str:
        """Where tensor j lives; for a streaming model, the frames of it that
        layer `reader` reads (its window when j is its first input), or the
        newest frame (where j's layer writes)."""
        if stream is not None and j in stream.history:
            k = stream.history[j]
            w = stream.window[reader] if reader is not None and layers[reader].sources[0] == j else 1
            return f"(state + {stream.state_offset[j] + (k - w) * stream.frame_size[j]})"
        if j < 0:
            return "frame" if stream is not None else "input"
        if j == last:
            return "output"
        return f"(arena + {plan.offsets[j] // elem})"

    starts = []
    for i, layer in enumerate(layers):
        starts.append(len(body))
        nm = ti.sanitize(layer.name)
        k = f"k{nm}"
        g = layer.geometry
        src = ptr(layer.sources[0], i)
        dst = ptr(i)
        n = sizes[i]
        bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
        reads = ", ".join("input" if j < 0 else ti.sanitize(layers[j].name) for j in layer.sources)
        p_start = len(p)
        p.append(f"\n        // [{i}] {layer.op_type} {nm} <- {reads}\n")
        if stream is not None and i in stream.history:
            body.append(_slide(stream, i, nm))

        if wide:
            weight_bytes += _emit_layer_16x8(p, body, layer, nm, k, src, dst, n, ptr)
            continue
        if weights_blob:
            bl = blob_layers[i]
            if bl.typedef is not None:
                p.append(f"        {bl.typedef.replace('@SIZE@', str(n))}\n")
                size_name = ("OutputLength" if bl.typedef.startswith(("typedef tinymind::QDense<",
                                                                      "typedef tinymind::QDensePalettized<"))
                             else "OutputSize")
                if layer.op_type not in ("Add", "Softmax", "Mul", "Sub", "Maximum", "Minimum", "PRelu"):
                    p.append(f"        static_assert({nm}_type::{size_name} == {n}, \"{nm}: output size\");\n")
            srcb = ptr(layer.sources[1], i) if len(layer.sources) > 1 else ""
            code = bl.code
            for kk, jj in enumerate(layer.sources):
                code = code.replace(f"@SRC{kk}@", ptr(jj, i))
            body.append(code.replace("@SRCB@", srcb).replace("@SRC@", src).replace("@DST@", dst)
                        .replace("@SIZE@", str(n)))
            if bl.reset:
                resets.append(bl.reset)
            weight_bytes += bl.weight_bytes
            continue

        def rq_array(count: int) -> None:
            if layer.per_channel:
                entries = [_rq(m, s, layer.output_zp, layer.act_min, layer.act_max)
                           for m, s in zip(layer.multipliers, layer.shifts)]
            else:
                entries = [_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp,
                               layer.act_min, layer.act_max)] * count
            rows = [", ".join(entries[r:r + 3]) for r in range(0, len(entries), 3)]
            p.append(f"        constexpr tinymind::Requantizer<int32_t, int8_t> {nm}_requantizers[{count}] = {{\n"
                     "            " + ",\n            ".join(rows) + "\n        };\n")

        int4_here = ((layer.op_type == "Dense" and int4_dense)
                     or (layer.op_type in ("Conv", "DepthwiseConv") and int4_conv))
        if int4_here:
            q4 = int4_records.setdefault(i, requantize_int4(layer))
            packed = pack_int4(q4.codes.reshape(-1).tolist())
            weight_bytes += len(packed)
            p.append(f"        // int4 per channel: {len(packed)} bytes, against {layer.weight.size} as int8.\n")
            prow = [", ".join(f"{v:3d}" for v in packed[r:r + 16]) for r in range(0, len(packed), 16)]
            p.append(f"        constexpr uint8_t {nm}_weights_int4[{len(packed)}] = {{\n            "
                     + ",\n            ".join(prow) + "\n        };\n")
            bias4 = "nullptr"
            if q4.biases is not None:
                brow = [", ".join(str(int(v)) for v in q4.biases[r:r + 8]) for r in range(0, len(q4.biases), 8)]
                p.append(f"        constexpr int32_t {nm}_biases_int4[{len(q4.biases)}] = {{\n            "
                         + ",\n            ".join(brow) + "\n        };\n")
                bias4 = f"{nm}_biases_int4"
            entries = [_rq(m, sh, layer.output_zp, layer.act_min, layer.act_max)
                       for m, sh in zip(q4.multipliers, q4.shifts)]
            rows = [", ".join(entries[r:r + 3]) for r in range(0, len(entries), 3)]
            p.append(f"        constexpr tinymind::Requantizer<int32_t, int8_t> {nm}_requantizers[{len(entries)}] = {{\n"
                     "            " + ",\n            ".join(rows) + "\n        };\n")
            if layer.op_type == "Dense":
                p.append(f"        typedef tinymind::QDenseInt4<int8_t, int32_t, int8_t, {g['NumInputs']}, "
                         f"{g['NumOutputs']}> {nm}_type;\n")
                size_name = "OutputLength"
            elif layer.op_type == "Conv":
                p.append(f"        typedef tinymind::QConv2DInt4<int8_t, int32_t, int8_t, {g['InputHeight']}, "
                         f"{g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, "
                         f"{g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                         f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}> {nm}_type;\n")
                size_name = "OutputSize"
            else:
                p.append(f"        typedef tinymind::QDepthwiseConv2DInt4<int8_t, int32_t, int8_t, {g['InputHeight']}, "
                         f"{g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, "
                         f"{g['StrideH']}, {g['StrideW']}, "
                         f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}> {nm}_type;\n")
                size_name = "OutputSize"
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{nm}_weights_int4, {bias4}, {layer.input_zp}, "
                     f"{nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::{size_name} == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
            continue
        if i in palettes:
            pal_bits, pal_per_channel = palettes[i]
            pal = palette_records.setdefault(i, palettize_int8(layer.weight, pal_bits, pal_per_channel))
            packed = pack_palette_indices(pal.indices.reshape(-1).tolist(), pal_bits)
            table_values = [v for t in pal.tables for v in t]
            weight_bytes += len(packed) + len(table_values)
            changed = int((pal.codes.astype("int64") != layer.weight.astype("int64")).sum())
            p.append(f"        // {pal_bits}-bit palette, {'one table per channel' if pal_per_channel else 'one table'} "
                     f"of {pal.stride}: {len(packed)} index bytes + {len(table_values)} table bytes, "
                     f"against {layer.weight.size} as int8; {changed} of {layer.weight.size} codes moved.\n")
            prow = [", ".join(f"{v:3d}" for v in packed[r:r + 16]) for r in range(0, len(packed), 16)]
            p.append(f"        constexpr uint8_t {nm}_palette_indices[{len(packed)}] = {{\n            "
                     + ",\n            ".join(prow) + "\n        };\n")
            trow = [", ".join(f"{v:4d}" for v in table_values[r:r + pal.stride])
                    for r in range(0, len(table_values), pal.stride)]
            p.append(f"        constexpr int8_t {nm}_palette_values[{len(table_values)}] = {{\n            "
                     + ",\n            ".join(trow) + "\n        };\n")
            outs = g["NumOutputs"] if layer.op_type == "Dense" else (
                g["NumFilters"] if layer.op_type == "Conv" else g["InputChannels"])
            rq_array(outs)
            tail = f"{pal_bits}, {'true' if pal_per_channel else 'false'}, {pal.stride}"
            if layer.op_type == "Dense":
                p.append(f"        typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, {g['NumInputs']}, "
                         f"{g['NumOutputs']}, {tail}> {nm}_type;\n")
                size_name = "OutputLength"
            elif layer.op_type == "Conv":
                p.append(f"        typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, {g['InputHeight']}, "
                         f"{g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, "
                         f"{g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                         f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, {tail}> {nm}_type;\n")
                size_name = "OutputSize"
            else:
                p.append(f"        typedef tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, "
                         f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                         f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                         f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}, {tail}> {nm}_type;\n")
                size_name = "OutputSize"
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{{{nm}_palette_indices, {nm}_palette_values}}, "
                     f"{bias}, {layer.input_zp}, {nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::{size_name} == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
            continue
        if layer.weight is not None:
            weight_bytes += int(layer.weight.size)
        if _is_general_conv(layer) or layer.op_type == "ConvTranspose":
            rq_array(g["NumFilters"])
            p.append(f"        {_general_conv_typedef(g, nm) if layer.op_type == 'Conv' else _conv_transpose_typedef(g, nm)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                     f"{nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
            continue
        pointwise = ((layer.op_type == "Conv" and _is_pointwise(layer))
                     or (layer.op_type == "Dense" and layer.per_channel))
        if pointwise:
            # A 1x1 convolution: the same arithmetic over the same OHWI weights
            # ([F][1][1][C] is [F][C]), through the pointwise kernels, which
            # sweep each filter across the pixels. A dense layer with
            # per-channel weights is the single-pixel case.
            if layer.op_type == "Dense":
                dims = f"1, 1, {g['NumInputs']}, {g['NumOutputs']}"
                g = dict(g, NumFilters=g["NumOutputs"])
            else:
                dims = f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['NumFilters']}"
            if layer.per_channel or i in adapted:
                rq_array(g["NumFilters"])
                p.append(f"        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, {dims}> "
                         f"{nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                         f"{nm}_requantizers}};\n")
            else:
                p.append(f"        typedef tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                         f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "Conv" or (layer.op_type == "Dense" and layer.per_channel):
            if layer.op_type == "Conv":
                dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                        f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                        f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
                filters = g["NumFilters"]
            else:
                dims = f"1, 1, {g['NumInputs']}, 1, 1, 1, 1, {g['NumOutputs']}"
                filters = g["NumOutputs"]
            if layer.per_channel or i in adapted:
                rq_array(filters)
                p.append(f"        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                         f"{nm}_requantizers}};\n")
            else:
                p.append(f"        typedef tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;\n")
                p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                         f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "Dense":
            p.append(f"        typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, "
                     f"{g['NumInputs']}, {g['NumOutputs']}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                     f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            p.append(f"        static_assert({nm}_type::OutputLength == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type in ("DepthwiseConv", "AveragePool"):
            dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                    f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            rq_array(g["NumFilters"])
            p.append(f"        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, {dims}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{k}_Weights, {bias}, {layer.input_zp}, "
                     f"{nm}_requantizers}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "MaxPool":
            p.append(f"        typedef tinymind::QMaxPool2D<int8_t, {g['InputHeight']}, {g['InputWidth']}, "
                     f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                     f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "AvgPool2D":
            if (g["KernelHeight"] == g["InputHeight"] and g["KernelWidth"] == g["InputWidth"]
                    and not _pool_pads(g)):
                p.append(f"        typedef tinymind::QGlobalAvgPool2D<int8_t, {_pool_accum(g, 8)}, {g['InputHeight']}, "
                         f"{g['InputWidth']}, {g['InputChannels']}> {nm}_type;\n")
            else:
                p.append(f"        typedef tinymind::QAvgPool2D<int8_t, {_pool_accum(g, 8)}, {g['InputHeight']}, "
                         f"{g['InputWidth']}, "
                         f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, "
                         f"{g['StrideW']}{_pool_pads(g)}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.act_min}, {layer.act_max}}};\n")
            p.append(f"        static_assert({nm}_type::OutputSize == {n}, \"{nm}: output size\");\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "Mean":
            # TFLite's integer MEAN: the zero-point-corrected window sum
            # through one requantizer whose multiplier folds in 1 / area.
            area = g["InputHeight"] * g["InputWidth"]
            ch = g["InputChannels"]
            acc, mult, shift = _mean_arith(layer, 8)
            p.append(f"        constexpr tinymind::Requantizer<{acc}, int8_t> {nm}_requantizer = "
                     f"{_rq(mult, shift, layer.output_zp, layer.act_min, layer.act_max)};\n")
            body.append(f"        for (std::size_t c = 0; c < {ch}; ++c)\n        {{\n"
                        f"            {acc} sum = 0;\n"
                        f"            for (std::size_t j = 0; j < {area}; ++j)\n            {{\n"
                        f"                sum += static_cast<int32_t>({src}[j * {ch} + c]) - ({layer.input_zp});\n"
                        f"            }}\n"
                        f"            {dst}[c] = model_detail::{nm}_requantizer.apply(sum);\n"
                        f"        }}\n")
        elif layer.op_type == "Add":
            a = qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale)
            nb = g.get("BroadcastSize", n) if g else n
            if nb != n or layer.weight is not None:
                # A broadcast or constant operand B (QAddBroadcast).
                p.append(f"        typedef tinymind::QAddBroadcast<int8_t, int8_t, int8_t, {n}, {nb}> {nm}_type;\n")
            else:
                p.append(f"        typedef tinymind::QAdd<int8_t, int8_t, int8_t, {n}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.input_zp}, {layer.input_b_zp}, "
                     f"{a['left_shift']}, {a['input_a_multiplier']}, {a['input_a_shift']}, "
                     f"{a['input_b_multiplier']}, {a['input_b_shift']}, "
                     f"{_rq(a['output_multiplier'], a['output_shift'], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            b = ptr(layer.sources[1], i) if layer.weight is None else f"model_detail::{nm}_b"
            if layer.weight is not None:
                vals = [int(v) for v in layer.weight.reshape(-1)]
                p.append(f"        constexpr int8_t {nm}_b[{len(vals)}] = {{{', '.join(str(v) for v in vals)}}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {b}, {dst});\n")
        elif layer.op_type == "Softmax":
            mult, left, diff = softmax_params(layer.input_scale, layer.beta)
            rows = softmax_rows(layer)
            p.append(f"        typedef tinymind::QSoftmaxFixedPoint1D<{rows}, {n // rows}> {nm}_type;\n")
            p.append(per_rounding(
                f"        constexpr {nm}_type {nm}_layer = {{{mult}, {left}, {diff}}};\n",
                "        constexpr {}_type {}_layer = {{{}, {}, {}}};\n".format(
                    nm, nm, *softmax_params(layer.input_scale, layer.beta, single=True))))
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "Mul":
            p.append(f"        typedef tinymind::QMulBroadcast<int8_t, int8_t, int8_t, {g['Size']}, "
                     f"{g['BroadcastSize']}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.input_zp}, {layer.input_b_zp}, "
                     f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            b = ptr(layer.sources[1], i) if layer.weight is None else f"model_detail::{nm}_b"
            if layer.weight is not None:
                vals = [int(v) for v in layer.weight.reshape(-1)]
                p.append(f"        constexpr int8_t {nm}_b[{len(vals)}] = {{{', '.join(str(v) for v in vals)}}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {b}, {dst});\n")
        elif layer.op_type == "Sub":
            a = qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale)
            p.append(f"        {_sub_typedef(g, nm, n)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.input_zp}, {layer.input_b_zp}, "
                     f"{a['left_shift']}, {a['input_a_multiplier']}, {a['input_a_shift']}, "
                     f"{a['input_b_multiplier']}, {a['input_b_shift']}, "
                     f"{_rq(a['output_multiplier'], a['output_shift'], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            b = ptr(layer.sources[1], i) if layer.weight is None else f"model_detail::{nm}_b"
            if layer.weight is not None:
                vals = [int(v) for v in layer.weight.reshape(-1)]
                p.append(f"        constexpr int8_t {nm}_b[{len(vals)}] = {{{', '.join(str(v) for v in vals)}}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {b}, {dst});\n")
        elif layer.op_type in ("Maximum", "Minimum"):
            p.append(f"        {_minmax_typedef(layer, nm, n)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
            b = ptr(layer.sources[1], i) if layer.weight is None else f"model_detail::{nm}_b"
            if layer.weight is not None:
                vals = [int(v) for v in layer.weight.reshape(-1)]
                p.append(f"        constexpr int8_t {nm}_b[{len(vals)}] = {{{', '.join(str(v) for v in vals)}}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {b}, {dst});\n")
        elif layer.op_type == "PRelu":
            vals = [int(v) for v in layer.weight.reshape(-1)]
            p.append(f"        typedef tinymind::QPRelu<int8_t, int8_t, {n}, {g['BroadcastSize']}> {nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.input_zp}, {layer.input_b_zp}, "
                     f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp)}, "
                     f"{_rq(layer.multipliers[1], layer.shifts[1], layer.output_zp)}}};\n")
            p.append(f"        constexpr int8_t {nm}_alpha[{len(vals)}] = {{\n            "
                     + _rows(vals, 16, str) + "\n        };\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, model_detail::{nm}_alpha, {dst});\n")
        elif layer.op_type == "Pad":
            p.append(f"        {_pad_typedef(g, nm)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{g['PadValue']}}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "ReduceMax":
            p.append(f"        typedef tinymind::QReduceMax<int8_t, {g['Outer']}, {g['Reduce']}, {g['Inner']}> "
                     f"{nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type in ("Slice", "Transpose"):
            p.append(f"        {_layout_typedef(layer, nm)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "BatchMatMul":
            p.append(f"        {_batch_matmul_typedef(g, nm)}\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{{layer.input_zp}, {layer.input_b_zp}, "
                     f"{_rq(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min, layer.act_max)}}};\n")
            b = ptr(layer.sources[1], i) if layer.weight is None else f"model_detail::{nm}_rhs"
            if layer.weight is not None:
                vals = [int(v) for v in layer.weight.reshape(-1)]
                p.append(f"        constexpr int8_t {nm}_rhs[{len(vals)}] = {{\n            "
                         + _rows(vals, 16, str) + "\n        };\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {b}, {dst});\n")
        elif layer.op_type == "LSTMSequence":
            vals = _lstm_values(layer)
            p.append(f"        {_lstm_typedef(g, nm)}\n")
            init = _lstm_init(layer, f"{k}_Weights", f"{k}_RecurrentWeights", f"{k}_Biases",
                              lambda key, kk: str(vals[key] if kk is None else vals[key][kk]))
            p.append(f"        constexpr {nm}_type {nm}_layer = {init};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "SVDF":
            vals = _svdf_values(layer)
            p.append(f"        {_svdf_typedef(g, nm)}\n")
            init = _svdf_init(f"{k}_Weights", f"{k}_TimeWeights", f"{k}_Biases", lambda key: str(vals[key]))
            p.append(f"        constexpr {nm}_type {nm}_layer = {init};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, state.{nm}, {dst});\n")
            resets.append(f"        model_detail::{nm}_layer.reset(state.{nm});\n")
            weight_bytes += int(layer.time_weight.size) * g["StateBits"] // 8
        elif layer.op_type in RESIZE_OPS:
            typedef, decls, init = _resize_decls(layer, nm)
            p.append(f"        {typedef}\n{decls}")
            p.append(f"        constexpr {nm}_type {nm}_layer = {init};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "ArgMax":
            p.append(f"        typedef tinymind::QArgMax<int8_t, int8_t, {g['Outer']}, {g['Axis']}, {g['Inner']}> "
                     f"{nm}_type;\n")
            p.append(f"        constexpr {nm}_type {nm}_layer = {{}};\n")
            body.append(f"        model_detail::{nm}_layer.forward({src}, {dst});\n")
        elif layer.op_type == "Concat":
            for kk, (ctype, init, _) in enumerate(_concat_slices(layer, nm)):
                ini = "{}" if init is None else f"{{{init[0]}, {_rq(*init[1])}}}"
                p.append(f"        constexpr {ctype} {nm}_{kk}_slice = {ini};\n")
                body.append(f"        model_detail::{nm}_{kk}_slice.forward({ptr(layer.sources[kk], i)}, {dst});\n")
        elif layer.op_type in LUT_OPS:
            if layer.lut is not None:
                lut = [int(v) for v in layer.lut]
            else:
                lut = activation_lut(layer.op_type, layer.input_scale, layer.input_zp,
                                     layer.output_scale, layer.output_zp)
            tables = []
            for values in (lut, lut if layer.lut_single is None else [int(v) for v in layer.lut_single]):
                if len(values) != 256 or any(v < -128 or v > 127 for v in values):
                    raise ValueError(f"{layer.name}: a lookup table needs 256 int8 entries")
                rows = [", ".join(f"{v:4d}" for v in values[r:r + 16]) for r in range(0, 256, 16)]
                tables.append(f"        constexpr int8_t {nm}_lut[256] = {{\n            "
                              + ",\n            ".join(rows) + "\n        };\n")
            p.append(per_rounding(*tables))
            body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                        f"            {dst}[j] = tinymind::qApplyLUT({src}[j], model_detail::{nm}_lut);\n"
                        f"        }}\n")
        elif layer.op_type == "Relu":
            body.append(f"        for (std::size_t j = 0; j < {n}; ++j)\n        {{\n"
                        f"            {dst}[j] = tinymind::qrelu<int8_t>({src}[j], {layer.output_zp});\n"
                        f"        }}\n")
        elif layer.op_type == "DetectionPostProcess":
            _emit_detection(p, body, layer, nm, ptr(layer.sources[0], i), ptr(layer.sources[1], i),
                            plan.offsets[i], det_scratch)
        else:
            raise ValueError(f"{layer.name}: no code generation for {layer.op_type}")
        if train is not None and i in train.specs:
            _make_trainable(p, body, p_start, starts[i], layer, nm, k, train.specs[i])

    if train is not None:
        p.append("\n        // Scales for backward().\n")
        for i in range(train.first, train.logits + 1):
            layer = layers[i]
            nm = ti.sanitize(layer.name)
            if layer.op_type in TRAIN_WEIGHT_OPS or layer.op_type == "AveragePool":
                _train_scales(p, layer, nm, train_value_type)
            spec = train.specs.get(i)
            if spec is not None and isinstance(spec[1], list):
                p.append(f"        constexpr uint16_t {nm}_train_channels[{len(spec[1])}] = "
                         f"{{{', '.join(str(c) for c in spec[1])}}};\n")
    for i, _, gap in overlapped:
        nm = ti.sanitize(layers[i].name)
        p.append(f"        // {nm} writes its output {gap} bytes below its input, over it.\n"
                 f"        static_assert(tinymind::QOverlap<{nm}_type>::supported() && "
                 f"tinymind::QOverlap<{nm}_type>::displacement() <= {gap}u,\n"
                 f"                      \"{nm}: its kernel may not write over its input this way\");\n")
    p.append("    } // namespace model_detail\n\n")
    blob = None
    if weights_blob:
        model_fields = _blob_model_fields(layers)
        fields = model_fields + [f for bl in blob_layers for f in bl.fields]
        offsets, payload_size = _blob_offsets(fields)
        layout_hash = _blob_layout_hash(layers, blob_layers, model_fields)
        blob = weights_blob_bytes = weights_blob_for(layers, palette_bits, palette_per_channel)
        assert weights_blob_bytes.layout_hash == layout_hash and weights_blob_bytes.payload_size == payload_size
        p.append("    /**\n"
                 "     * Every trained value of the model, filled by bindWeights() from a weight\n"
                 "     * blob: the int8 and uint8 arrays point into the blob, which must stay\n"
                 "     * where it is for as long as these params are used; the rest are copies.\n"
                 "     */\n")
        p.append("    struct ModelParams\n    {\n")
        for f in fields:
            p.append("        " + _BLOB_MEMBER[f.kind].format(n=f.name, c=f.count) + "\n")
        p.append("    };\n\n")
        p.append(f"    constexpr uint32_t kModelLayoutHash = 0x{layout_hash:08X}u;\n")
        p.append(f"    constexpr uint32_t kModelBlobPayloadSize = {payload_size};\n")
        p.append(f"    constexpr std::size_t kModelBlobSize = tinymind::kWeightBlobHeaderSize + {payload_size};\n\n")
        p.append("    /**\n"
                 "     * Check a weight blob (size bytes at blob) and fill params from it. Anything\n"
                 "     * but WeightBlobStatus::Ok leaves params unusable: keep the previous params\n"
                 "     * (a second ModelParams) to fall back to. header, when not nullptr, receives\n"
                 "     * the blob's model version and CRC.\n"
                 "     */\n")
        p.append("    inline tinymind::WeightBlobStatus bindWeights(const uint8_t* blob, std::size_t size, "
                 "ModelParams& params,\n"
                 "                                                  tinymind::WeightBlobHeader* header = nullptr)\n"
                 "    {\n"
                 "        const tinymind::WeightBlobStatus status =\n"
                 "            tinymind::checkWeightBlob(blob, size, kModelLayoutHash, kModelBlobPayloadSize, header);\n"
                 "        if (status != tinymind::WeightBlobStatus::Ok)\n        {\n"
                 "            return status;\n        }\n"
                 "        const uint8_t* const payload = blob + tinymind::kWeightBlobHeaderSize;\n"
                 "        bool ok = true;\n")
        for f, off in zip(fields, offsets):
            p.append(_blob_bind_line(f, off))
        p.append("        return ok ? tinymind::WeightBlobStatus::Ok : tinymind::WeightBlobStatus::ParameterOutOfRange;\n"
                 "    }\n\n")
    if train is not None:
        _emit_training(p, layers, sizes, train, train_value_type)
    starts.append(len(body))
    chunks = ["".join(body[starts[i]:starts[i + 1]]) for i in range(len(layers))]
    outs = [ptr(i) for i in range(len(layers))]
    out_sizes = [sizes[i] for i in range(len(layers))]
    if stage:
        chunks[0] = _row_stage(layers, stage, chunks, ptr, row_windows, act)
        for i in range(1, stage):
            chunks[i] = ""
        for i in range(stage - 1):
            outs[i], out_sizes[i] = f"static_cast<const {act}*>(nullptr)", 0
    if detection:
        outs[last] = f"static_cast<const {act}*>(nullptr)"     # the detections are no activation
    out_param = "ModelDetections& output" if detection else f"{act}* output"
    p.append("    // A forward() / step() hook: before(layer) runs before layer `layer` (an\n"
             "    // index into kModelLayerNames), after(layer, out, size) after it, with its\n"
             "    // output (size values on the grid kModelLayerOutputScale[layer] /\n"
             "    // kModelLayerOutputZeroPoint[layer]), valid until a later layer reuses its\n"
             "    // bytes. Use it to time layers or to trace activations. ModelNoHook does\n"
             "    // nothing and compiles away."
             + (" The detection step, the last layer, reports nullptr and 0.\n" if detection else "\n")
             + (f"    // Layers 0 to {stage - 1} run as one row-streamed stage, inside layer 0's\n"
                f"    // hooks; the outputs of layers 0 to {stage - 2} never exist in full, so they\n"
                "    // report nullptr and 0.\n" if stage else ""))
    p.append("    struct ModelNoHook\n    {\n"
             "        void before(std::size_t) {}\n"
             f"        void after(std::size_t, const {act}*, std::size_t) {{}}\n"
             "    };\n\n")

    def hooked(indent: str = "        ") -> str:
        out = []
        for i in range(len(layers)):
            out.append(f"{indent}hook.before({i});\n")
            out.append(chunks[i])
            out.append(f"{indent}hook.after({i}, {outs[i]}, {out_sizes[i]});\n")
        return "".join(out)

    unused_arena = plan.arena_size == 0
    sp = "ModelState& state, " if stateful else ""
    sa = "state, " if stateful else ""
    if stateful:
        rp = "const ModelParams& params, " if weights_blob else ""
        p.append("    /**\n"
                 "     * Write TFLite Micro's initial state (each SVDF history at its zero\n"
                 "     * point for an int8 state, 0 for an int16 one).\n"
                 "     */\n"
                 f"    inline void reset({rp}ModelState& state)\n    {{\n" + "".join(resets) + "    }\n\n")
    if stream is None:
        p.append("    /**\n"
                 f"     * Run the model: input (kModelInputSize {act[:-2]} values on the input grid)\n"
                 "     * to output (kModelOutputSize values on the output grid). arena\n"
                 "     * holds every intermediate activation; its contents need not be\n"
                 "     * kept between calls. hook (see ModelNoHook) is called around\n"
                 "     * every layer.\n"
                 "     */\n")
        pp = ("const ModelParams& params, " if weights_blob
              else ("const ModelTrainable& params, " if train is not None else ""))
        pa = "params, " if (weights_blob or train is not None) else ""
        p.append(f"    template<typename Hook>\n"
                 f"    inline void forward({pp}const {act}* input, {out_param}, {sp}{act}* arena, Hook& hook)\n    {{\n")
        if unused_arena:
            p.append("        (void)arena;\n")
        if pa and "params." not in "".join(chunks):
            p.append("        (void)params;\n")   # a model of layers without constants
        p.append(hooked())
        p.append("    }\n\n")
        p.append(f"    inline void forward({pp}const {act}* input, {out_param}, {sp}{act}* arena)\n    {{\n"
                 "        ModelNoHook hook;\n"
                 f"        forward({pa}input, output, {sa}arena, hook);\n"
                 "    }\n\n")
        p.append("    /**\n"
                 "     * Run one layer of forward(): calling it for layer 0, 1, ...,\n"
                 "     * kModelLayerCount - 1 in turn computes what forward() does, so the\n"
                 "     * work can be spread across ticks or between other tasks. arena must\n"
                 "     * be left alone between the calls, and input must stay valid until\n"
                 "     * layer kModelInputLastReader has run. A layer index out of range does\n"
                 "     * nothing.\n"
                 + (f"     * Layer 0 runs layers 0 to {stage - 1}, the row-streamed stage, and\n"
                    f"     * layers 1 to {stage - 1} do nothing.\n" if stage else "")
                 + "     */\n")
        p.append(f"    inline void forwardLayer(std::size_t layer, {pp}const {act}* input, {out_param}, "
                 f"{sp}{act}* arena)\n"
                 "    {\n        (void)input;\n        (void)output;\n        (void)arena;\n"
                 + ("        (void)params;\n" if (weights_blob or train is not None) else "")
                 +
                 "        switch (layer)\n        {\n")
        for i in range(len(layers)):
            body_i = "".join("    " + line if line.strip() else line
                             for line in chunks[i].splitlines(keepends=True))
            p.append(f"        case {i}:\n        {{\n{body_i}            break;\n        }}\n")
        p.append("        default:\n            break;\n        }\n    }\n")
        if train is not None:
            p.append("\n")
            _emit_backward(p, layers, sizes, train, ptr)
        if adapted:
            _emit_adaptation(p, layers, adapted, chunks, adapt_pixel_step, act, out_param, unused_arena)
    else:
        hk, fk, ok = (stream.history.get(-1, 0), stream.frame_size[-1], stream.state_offset.get(-1, 0))
        p.append("    /**\n"
                 "     * Clear the state: every history frame becomes the real value 0 (its\n"
                 "     * tensor's zero point). Call once before the first step().\n"
                 "     */\n")
        p.append(f"    inline void reset({act}* state)\n    {{\n")
        if not stream.history:
            p.append("        (void)state;\n")
        for j in sorted(stream.history):
            zp = in_zp if j < 0 else layers[j].output_zp
            span = stream.history[j] * stream.frame_size[j]
            p.append(f"        for (std::size_t b = 0; b < {span}; ++b)\n        {{\n"
                     f"            state[{stream.state_offset[j]} + b] = {zp};\n        }}\n")
        p.append("    }\n\n")
        p.append("    /**\n"
                 f"     * Feed one input frame (kModelInputSize {act[:-2]} values on the input grid)\n"
                 "     * and compute the output for the window of kModelReceptiveFrames frames\n"
                 "     * that ends with it (kModelOutputSize values on the output grid): the\n"
                 "     * whole-window model's output for that window, bit for bit, from the\n"
                 "     * kModelReceptiveFrames-th frame after reset() on. state\n"
                 "     * (kModelStateSize bytes, aligned to kModelStateAlignment) carries the\n"
                 "     * history between calls; arena is scratch, as for forward(). hook (see\n"
                 "     * ModelNoHook) is called around every layer.\n"
                 "     */\n")
        p.append(f"    template<typename Hook>\n"
                 f"    inline void step(const {act}* frame, {act}* output, {act}* state, {act}* arena, Hook& hook)\n"
                 "    {\n")
        if unused_arena:
            p.append("        (void)arena;\n")
        if hk:
            p.append(f"        // Slide the input history one frame and append the new frame.\n"
                     f"        for (std::size_t b = 0; b < {(hk - 1) * fk}; ++b)\n        {{\n"
                     f"            state[{ok} + b] = state[{ok + fk} + b];\n        }}\n"
                     f"        for (std::size_t b = 0; b < {fk}; ++b)\n        {{\n"
                     f"            state[{ok + (hk - 1) * fk} + b] = frame[b];\n        }}\n")
        p.append(hooked())
        p.append("    }\n\n")
        p.append(f"    inline void step(const {act}* frame, {act}* output, {act}* state, {act}* arena)\n    {{\n"
                 "        ModelNoHook hook;\n"
                 "        step(frame, output, state, arena, hook);\n"
                 "    }\n")
    if uncertainty:
        softmax_out = layers[last].op_type == "Softmax"
        score_t = "uint16_t" if wide else "uint8_t"
        score_max = 65535 if wide else 255
        what = ("the largest probability turned around (qMaxProbUncertainty)" if softmax_out else
                "the gap between the two largest outputs turned around (qMarginUncertainty)")
        p.append("    // Uncertainty of an output (cpp/quncertainty.hpp), larger is less certain,\n"
                 f"    // in [0, {score_max}]: {what}.\n"
                 "    // predicted, when not null, receives the index of the largest output.\n"
                 f"    inline {score_t} modelUncertainty(const {act}* output, std::size_t* predicted = nullptr)\n    {{\n"
                 f"        return tinymind::{'qMaxProbUncertainty' if softmax_out else 'qMarginUncertainty'}"
                 "(output, kModelOutputSize, predicted);\n    }\n\n")
    if fomo is not None:
        gh, gw, gc = fomo_grid
        p.append("    // Centroid detection from the output (cpp/qfomo.hpp): a "
                 f"{gh} x {gw} grid of {gc} class scores\n"
                 "    // per cell, class 0 the background; at most "
                 f"{fomo} detections, strongest first.\n"
                 f"    typedef tinymind::QFomoDecoder<{gh}, {gw}, {gc}, {fomo}> ModelFomoDecoder;\n\n")
    if recon is not None:
        unit = "steps" if wide else "1/256 steps"
        p.append("    // Reconstruction error of this autoencoder (cpp/qanomaly.hpp), larger is\n"
                 f"    // more anomalous: the root mean squared difference between the input given\n"
                 f"    // to forward() and the output it wrote, in {unit} of the output grid.\n"
                 f"    constexpr tinymind::QReconstructionError<{act}> kModelReconstruction = "
                 f"{{{recon[0]}, {recon[1]}, {recon[2]}}};\n\n"
                 f"    inline uint16_t modelReconstructionError(const {act}* input, const {act}* output)\n    {{\n"
                 "        return kModelReconstruction.score(input, output, kModelInputSize);\n    }\n\n")
    p.append(f"    constexpr std::size_t kModelWeightBytes = {weight_bytes};\n")
    if nested_namespace:
        p.append(f"}} // namespace {nested_namespace}\n")
    p.append(f"}} // namespace {namespace}\n")

    text = "".join(p)
    for i in sorted(banded):
        nm = ti.sanitize(layers[i].name)
        text, count = re.subn(
            r"typedef (tinymind::Q(?:DepthwiseConv2D|PointwiseConv2D|PointwiseConv2DPerChannel)<[^;]*>) "
            + re.escape(nm) + r"_type;",
            lambda m: f"typedef tinymind::QBanded<{m.group(1)}, {banded[i]}> {nm}_type;", text)
        assert count == 1, (nm, count)
    for i in range(stage):
        nm = ti.sanitize(layers[i].name)
        if not re.search(r"typedef tinymind::Q(?:Conv2D|Conv2DPerChannel|DepthwiseConv2D|PointwiseConv2D|"
                         r"PointwiseConv2DPerChannel|MaxPool2D|AvgPool2D)<[^;]*> " + re.escape(nm) + r"_type;", text):
            raise ValueError(f"{layers[i].name}: its generated form is not one a row-streamed stage runs")
    with open(path, "w") as f:
        f.write(text)
    return GeneratedModel(plan=plan, sizes=sizes, input_size=in_size, train=train,
                          output_size=layers[-1].geometry["MaxDetections"] if detection else sizes[last],
                          weight_bytes=weight_bytes,
                          int4_layers=[int4_records[i] for i in sorted(int4_records)],
                          palette_layers=palette_records, stream=stream, blob=blob,
                          stateful=bool(stateful), adapted=adapted,
                          overlapped=[(i, j, gap) for i, j, gap in overlapped], overlap=dict(overlaps),
                          banded=dict(banded), row_stream=stage, row_windows=row_windows, reconstruction=recon)


def check_reconstruction_order(model_path: str) -> None:
    """Refuse an ONNX autoencoder whose input and output values the generated
    model keeps in different orders. A map of several channels and pixels is
    NCHW in ONNX and NHWC in tinymind; a vector keeps the graph's order. So
    a map of several channels against a vector (an encoder of images whose
    last layer is dense) would compare unrelated values."""
    import onnx
    graph = onnx.load(model_path).graph
    constants = {t.name for t in graph.initializer}

    def shape(value) -> tuple:
        return tuple(d.dim_value for d in value.type.tensor_type.shape.dim)[1:]

    def reordered(dims: tuple) -> bool:
        # 0 is a dimension the graph does not fix: assume it is above 1.
        return len(dims) > 1 and dims[0] != 1 and any(d != 1 for d in dims[1:])
    x = shape(next(v for v in graph.input if v.name not in constants))
    y = shape(graph.output[0])
    if x != y and (reordered(x) or reordered(y)):
        raise ValueError(f"{graph.output[0].name}: reconstruction= needs an output of the input's shape; the graph "
                         f"gives {y} for an input of {x} (without the batch), and the generated model keeps a map "
                         "of several channels in NHWC order but a vector in the graph's order")


def import_onnx_model_with_code(model_path: str, weights_path: str, model_header_path: str,
                                namespace: str, alignment: int = 4, in_place: bool = True,
                                int4_dense: bool = False, nested_namespace: Optional[str] = None,
                                activation_bits: int = 8, int4_conv: bool = False,
                                streaming: bool = False, palette_bits: Optional[int] = None,
                                palette_per_channel: bool = True, weights_blob: bool = False,
                                trainable: Optional[dict] = None, train_value_type: str = "float",
                                adapt: Optional[list] = None, adapt_pixel_step: int = 1,
                                overlap=True, overlap_band_rows: int = 1, uncertainty: bool = False,
                                fomo: Optional[int] = None, row_stream=False, reconstruction: bool = False,
                                include_dir: str = ""):
    """Parse an ONNX model and write both the weights header and model.hpp.
    Returns (layers, GeneratedModel). streaming: write step() instead of
    forward() (see plan_stream). weights_blob: model.hpp binds its trained
    values from a weight blob (GeneratedModel.blob; see emit_model_header).
    include_dir: "tinymind" includes the library as <tinymind/...> (see
    emit_model_header).
    reconstruction: the model is an autoencoder; also write
    modelReconstructionError() (see emit_model_header). Its input and output
    must be vectors or maps of one shape: tinymind's maps are NHWC, so a
    vector that the graph holds in NCHW order does not line up with one."""
    if reconstruction:
        check_reconstruction_order(model_path)
    layers = ti.import_onnx_model(model_path, weights_path, namespace)
    generated = emit_model_header(model_header_path, namespace, layers,
                                  os.path.basename(weights_path), alignment=alignment, in_place=in_place,
                                  int4_dense=int4_dense, nested_namespace=nested_namespace,
                                  activation_bits=activation_bits, int4_conv=int4_conv, streaming=streaming,
                                  palette_bits=palette_bits, palette_per_channel=palette_per_channel,
                                  weights_blob=weights_blob, trainable=trainable,
                                  train_value_type=train_value_type, adapt=adapt,
                                  adapt_pixel_step=adapt_pixel_step, overlap=overlap,
                                  overlap_band_rows=overlap_band_rows, uncertainty=uncertainty, fomo=fomo,
                                  row_stream=row_stream, reconstruction=reconstruction,
                                  include_dir=include_dir)
    return layers, generated
