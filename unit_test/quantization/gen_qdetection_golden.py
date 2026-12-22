# Copyright (c) 2026 Dan McLeran
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Golden outputs for QDetectionPostProcess from TFLite Micro's own
TFLite_Detection_PostProcess kernel.

For each case it builds a .tflite model by hand: two int8 inputs (box
encodings [1, N, stride] and class scores [1, N, C']), a DEQUANTIZE for each,
a constant float anchor tensor and the custom operator with its flexbuffer
options, as an int8 SSD model ends. It runs TFLite Micro's Python interpreter
on random int8 heads and writes qdetection_golden.hpp: the options, the
grids, the anchors, the inputs and TFLite Micro's four outputs, floats as
their bits. The cases cover the fast and the regular form, with and without
a background column, a box stride above 4, a per-class limit below and above
the number of anchors, coarse score grids with many ties, and clustered
anchors so that suppression happens.

Needs tensorflow and tflite-micro in a venv, never the system Python; not
run in CI (apps/import_tflite/requirements.txt lists both):

    python gen_qdetection_golden.py qdetection_golden.hpp
"""

import itertools
import os
import sys

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from tflite_micro.python.tflite_micro import runtime  # noqa: E402
from tflite_micro.tensorflow.lite.micro.python import schema_py_generated as S  # noqa: E402

with open(__file__) as _source:
    LICENSE = "".join(itertools.takewhile(lambda line: line.startswith("#"), _source))

# name, boxes, classes, background, stride, max detections, regular, per class,
# score threshold, iou threshold, box grid, score grid, y/x scale, h/w scale,
# anchor layout, input sets. Layout "duplicate" repeats the first half of the
# anchors and of each box-encoding set in the second half, so pairs of boxes
# are identical (IoU exactly 1, against a threshold of 1); scores "near" are
# drawn from -3 to 3 only, so many sit exactly on the threshold.
CASES = (
    ("FastBackground", 64, 3, True, 4, 64, False, 100, 0.3, 0.5, (0.05, 0), (1 / 256, -128), 10.0, 5.0, "random", 4),
    ("FastNoBackground", 40, 5, False, 6, 6, False, 100, 0.0, 0.4, (0.04, 3), (0.02, -10), 8.0, 4.0, "random", 4),
    ("FastTies", 48, 2, True, 4, 48, False, 100, 0.2, 0.3, (0.06, 0), (0.25, -2), 10.0, 5.0, "grid", 4),
    ("RegularBackground", 64, 4, True, 4, 24, True, 5, 0.25, 0.6, (0.05, 0), (1 / 256, -128), 10.0, 5.0, "random", 4),
    ("RegularNoBackground", 50, 2, False, 4, 20, True, 100, 0.5, 0.3, (0.03, -4), (1 / 128, 0), 10.0, 5.0, "grid", 4),
    ("RegularTies", 36, 3, True, 4, 8, True, 3, 0.1, 0.45, (0.08, 1), (0.2, -3), 5.0, 2.0, "grid", 4),
    ("FastDuplicates", 32, 2, True, 4, 32, False, 100, 0.1, 1.0, (0.05, 0), (1 / 256, -128), 10.0, 5.0,
     "duplicate", 4),
    ("RegularDuplicates", 32, 2, False, 4, 32, True, 100, 0.1, 1.0, (0.05, 0), (1 / 256, -128), 10.0, 5.0,
     "duplicate", 4),
    ("FastNearThreshold", 64, 1, False, 4, 64, False, 100, 0.5, 0.5, (0.05, 0), (0.25, -2), 10.0, 5.0,
     "near", 4),
    ("RegularNearThreshold", 64, 2, True, 4, 64, True, 100, 0.5, 0.5, (0.05, 0), (0.25, -2), 10.0, 5.0,
     "near", 4),
    # y_scale, x_scale, h_scale and w_scale all different, so that a table
    # read for the wrong coordinate changes the boxes.
    ("RegularAsymmetric", 48, 3, True, 4, 20, True, 8, 0.3, 0.5, (0.05, 0), (1 / 256, -128), (8.0, 12.0),
     (4.0, 6.0), "grid", 4),
)


def tensor(name, shape, ttype, buf, q=None):
    t = S.TensorT()
    t.name, t.shape, t.type, t.buffer = name, list(shape), ttype, buf
    if q is not None:
        qp = S.QuantizationParametersT()
        qp.scale, qp.zeroPoint = [float(q[0])], [int(q[1])]
        t.quantization = qp
    return t


def build(n, cb, stride, anchors, box_q, cls_q, opts, n_out):
    m = S.ModelT()
    m.version = 3
    m.buffers = [S.BufferT()]

    def buf(data=None):
        b = S.BufferT()
        if data is not None:
            b.data = list(np.frombuffer(data, np.uint8))
        m.buffers.append(b)
        return len(m.buffers) - 1

    sg = S.SubGraphT()
    sg.tensors = [tensor("box_q", (1, n, stride), S.TensorType.INT8, buf(), box_q),
                  tensor("cls_q", (1, n, cb), S.TensorType.INT8, buf(), cls_q),
                  tensor("box_f", (1, n, stride), S.TensorType.FLOAT32, buf()),
                  tensor("cls_f", (1, n, cb), S.TensorType.FLOAT32, buf()),
                  tensor("anchors", (n, 4), S.TensorType.FLOAT32, buf(anchors.astype(np.float32).tobytes())),
                  tensor("boxes", (1, n_out, 4), S.TensorType.FLOAT32, buf()),
                  tensor("classes", (1, n_out), S.TensorType.FLOAT32, buf()),
                  tensor("scores", (1, n_out), S.TensorType.FLOAT32, buf()),
                  tensor("num", (1,), S.TensorType.FLOAT32, buf())]
    sg.inputs, sg.outputs = [0, 1], [5, 6, 7, 8]
    deq, cus = S.OperatorCodeT(), S.OperatorCodeT()
    deq.builtinCode = deq.deprecatedBuiltinCode = S.BuiltinOperator.DEQUANTIZE
    cus.builtinCode = cus.deprecatedBuiltinCode = S.BuiltinOperator.CUSTOM
    cus.customCode = "TFLite_Detection_PostProcess"
    m.operatorCodes = [deq, cus]
    ops = []
    for a, b in ((0, 2), (1, 3)):
        o = S.OperatorT()
        o.opcodeIndex, o.inputs, o.outputs = 0, [a], [b]
        ops.append(o)
    o = S.OperatorT()
    o.opcodeIndex, o.inputs, o.outputs = 1, [2, 3, 4], [5, 6, 7, 8]
    fbb = flexbuffers.Builder()
    with fbb.Map():
        for k, v in opts.items():
            if isinstance(v, bool):
                fbb.Bool(k, v)
            elif isinstance(v, int):
                fbb.Int(k, v)
            else:
                fbb.Float(k, v)
    o.customOptions = list(fbb.Finish())
    o.customOptionsFormat = S.CustomOptionsFormat.FLEXBUFFERS
    ops.append(o)
    sg.operators = ops
    m.subgraphs = [sg]
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def make_anchors(n, layout, rng):
    if layout == "duplicate":
        half = make_anchors(n // 2, "random", rng)
        return np.concatenate([half, half])
    if layout == "grid":
        side = int(np.ceil(np.sqrt(n)))
        cells = [((r + 0.5) / side, (c + 0.5) / side) for r in range(side) for c in range(side)][:n]
        size = 1.8 / side            # neighbours overlap
        return np.array([(y, x, size, size) for y, x in cells])
    return np.stack([rng.uniform(0.2, 0.8, n), rng.uniform(0.2, 0.8, n),
                     rng.uniform(0.1, 0.4, n), rng.uniform(0.1, 0.4, n)], 1)


def bits(values):
    return np.asarray(values, np.float32).reshape(-1).view(np.uint32)


def array(out, ctype, name, values, fmt):
    vals = [fmt(v) for v in np.asarray(values).reshape(-1)]
    out.append(f"    constexpr {ctype} {name}[{len(vals)}] = {{")
    for start in range(0, len(vals), 12):
        out.append("        " + ", ".join(vals[start:start + 12]) + ",")
    out.append("    };")


def main(path):
    rng = np.random.default_rng(29)
    license = [line[2:] if line.startswith("# ") else line[1:] for line in LICENSE.strip().splitlines()]
    out = ["/**"] + ["* " + line if line else "*" for line in license] + ["*/", "",
           "// Generated by gen_qdetection_golden.py from TFLite Micro's TFLite_Detection_PostProcess",
           "// kernel. Do not edit.", "", "#pragma once", "", "#include <cstddef>", "#include <cstdint>", "",
           "namespace qdetection_golden", "{"]
    hexu = lambda v: f"0x{int(v):08X}u"  # noqa: E731
    for (name, n, c, background, stride, max_det, regular, per_class, score_thr, iou_thr, box_q, cls_q,
         yx_scale, hw_scale, layout, sets) in CASES:
        cb = c + (1 if background else 0)
        ys, xs = yx_scale if isinstance(yx_scale, tuple) else (yx_scale, yx_scale)
        hs, ws = hw_scale if isinstance(hw_scale, tuple) else (hw_scale, hw_scale)
        anchors = make_anchors(n, layout, rng)
        opts = dict(max_detections=max_det, max_classes_per_detection=1, detections_per_class=per_class,
                    use_regular_nms=regular, nms_score_threshold=float(score_thr), nms_iou_threshold=float(iou_thr),
                    num_classes=c, y_scale=ys, x_scale=xs, h_scale=hs, w_scale=ws)
        blob = build(n, cb, stride, anchors, box_q, cls_q, opts, max_det)
        it = runtime.Interpreter.from_bytes(blob, arena_size=1 << 20)
        boxes_in, scores_in, boxes_out, classes_out, scores_out, counts = [], [], [], [], [], []
        for _ in range(sets):
            b = rng.integers(-128, 128, (1, n, stride)).astype(np.int8)
            if layout == "duplicate":
                b[0, n // 2:] = b[0, :n // 2]
            if layout == "near":
                s = rng.integers(-3, 4, (1, n, cb)).astype(np.int8)
            else:
                s = rng.integers(-128, 128, (1, n, cb)).astype(np.int8)
            it.set_input(b, 0)
            it.set_input(s, 1)
            it.invoke()
            k = int(np.array(it.get_output(3)).reshape(-1)[0])
            bo = np.zeros((max_det, 4), np.float32)
            co = np.zeros(max_det, np.int32)
            so = np.zeros(max_det, np.float32)
            bo[:k] = np.array(it.get_output(0)).reshape(-1, 4)[:k]
            co[:k] = np.array(it.get_output(1)).reshape(-1)[:k].astype(np.int32)
            so[:k] = np.array(it.get_output(2)).reshape(-1)[:k]
            boxes_in.append(b)
            scores_in.append(s)
            boxes_out.append(bo)
            classes_out.append(co)
            scores_out.append(so)
            counts.append(k)
        assert max(counts) > 1, (name, counts)
        print(f"{name}: detections per set {counts}")
        p = f"k{name}"
        out.append(f"    // {name}: {n} anchors, {c} classes{' + background' if background else ''}, stride {stride}, "
                   f"{'regular' if regular else 'fast'} NMS, at most {max_det}")
        out.append(f"    constexpr std::size_t {p}Sets = {sets};")
        out.append(f"    constexpr uint32_t {p}BoxScaleBits = {hexu(bits([box_q[0]])[0])};")
        out.append(f"    constexpr int32_t {p}BoxZeroPoint = {box_q[1]};")
        out.append(f"    constexpr uint32_t {p}ScoreScaleBits = {hexu(bits([cls_q[0]])[0])};")
        out.append(f"    constexpr int32_t {p}ScoreZeroPoint = {cls_q[1]};")
        out.append(f"    constexpr uint32_t {p}ScoreThresholdBits = {hexu(bits([score_thr])[0])};")
        out.append(f"    constexpr uint32_t {p}IouThresholdBits = {hexu(bits([iou_thr])[0])};")
        for key, value in (("Y", ys), ("X", xs), ("H", hs), ("W", ws)):
            out.append(f"    constexpr uint32_t {p}{key}ScaleBits = {hexu(bits([value])[0])};")
        array(out, "uint32_t", f"{p}AnchorBits", bits(anchors), hexu)
        array(out, "int8_t", f"{p}BoxEncodings", np.stack(boxes_in), str)
        array(out, "int8_t", f"{p}ClassScores", np.stack(scores_in), str)
        array(out, "uint32_t", f"{p}BoxBits", bits(np.stack(boxes_out)), hexu)
        array(out, "int32_t", f"{p}Classes", np.stack(classes_out), str)
        array(out, "uint32_t", f"{p}ScoreBits", bits(np.stack(scores_out)), hexu)
        array(out, "uint32_t", f"{p}Counts", counts, str)
    out.append("}")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
