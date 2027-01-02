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

Tests for the ONNX importer: real ONNX Runtime quantized models, imported,
compiled against tinymind's int8 layers and run, compared with ONNX Runtime.

    make test PY=<python with torch, onnx, onnxruntime, numpy>

Each end-to-end case exports a small PyTorch model to ONNX, quantizes it with
onnxruntime.quantization.quantize_static (QDQ and QOperator, per-tensor and
per-channel), imports it, generates a C++ program that builds the matching
QConv2D / QConv2DPerChannel / QDense chain from the emitted weights.hpp,
compiles it with g++, and feeds both runtimes the same int8 inputs. The int8
outputs must agree to within 1 LSB (ONNX Runtime and tinymind round the
requantization differently), and almost all must agree exactly.

The models are chosen so a wrong mapping cannot pass: a non-square kernel
with unequal strides and padding (catches OIHW vs OHWI and pad order), a
second convolution (catches a wrong NHWC order between convolutions), a
Flatten into a dense layer (catches the NCHW-to-NHWC column order) and a
MatMul without bias (catches an untransposed [in][out] weight).

The graph cases (GraphModels) run a small residual network -- convolution,
max pooling, a depthwise convolution, a pointwise one, a residual Add, average
pooling, global average pooling, a dense layer and optionally a softmax --
through a C++ program that wires every record by its `sources` onto
QConv2D, QMaxPool2D, QDepthwiseConv2D, QAdd (buildQAddParams), QDense and
QSoftmaxFixedPoint1D.
"""

import copy
import os
import types
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import tinymind_import_onnx as ti  # noqa: E402
import tinymind_model_codegen as cg  # noqa: E402

try:
    import onnx  # noqa: F401
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_static)
    HAVE_STACK = True
except ImportError:  # pragma: no cover - exercised only without the deps
    HAVE_STACK = False

GXX = shutil.which("g++")


# ---------------------------------------------------------------------------
# Model building and quantization.
# ---------------------------------------------------------------------------

if HAVE_STACK:
    class ConvNet(nn.Module):
        """Conv(3x2, stride 1x2, pad 1x0) + ReLU -> Conv(3x3, stride 2) + ReLU
        -> Flatten -> Linear + ReLU -> Linear without bias (exports MatMul)."""

        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(2, 3, kernel_size=(3, 2), stride=(1, 2), padding=(1, 0))
            self.c2 = nn.Conv2d(3, 4, kernel_size=3, stride=2)
            self.f1 = nn.Linear(4 * 3 * 2, 6)
            self.f2 = nn.Linear(6, 5, bias=False)

        def forward(self, x):
            h = torch.relu(self.c1(x))
            h = torch.relu(self.c2(h))
            h = torch.relu(self.f1(h.flatten(1)))
            return self.f2(h)

    INPUT_SHAPE = (1, 2, 8, 10)

    class Reader(CalibrationDataReader):
        def __init__(self, name, shape, seed):
            rng = np.random.default_rng(seed)
            self._it = iter([{name: rng.standard_normal(shape).astype(np.float32)} for _ in range(32)])

        def get_next(self):
            return next(self._it, None)


def export_and_quantize(model, shape, workdir, fmt, per_channel, tag,
                        activation_type=None, weight_type=None, edit_fp32=None, opset=13):
    torch.manual_seed(0)
    fp32 = os.path.join(workdir, f"{tag}_fp32.onnx")
    torch.onnx.export(model.eval(), torch.zeros(shape), fp32, input_names=["input"],
                      output_names=["out"], opset_version=opset, dynamo=False)
    if edit_fp32 is not None:
        # Rewrite the float graph (an attribute torch never exports) before
        # it is quantized.
        m = onnx.load(fp32)
        edit_fp32(m)
        onnx.save(m, fp32)
    out = os.path.join(workdir, f"{tag}_{fmt}_{int(per_channel)}.onnx")
    quantize_static(fp32, out, Reader("input", shape, 1),
                    quant_format=getattr(QuantFormat, fmt),
                    weight_type=weight_type or QuantType.QInt8,
                    activation_type=activation_type or QuantType.QInt8,
                    per_channel=per_channel)
    return out


# ---------------------------------------------------------------------------
# C++ harness generation.
# ---------------------------------------------------------------------------

def harness_source(layers, namespace, header):
    """C++ program that runs the imported weight layers in order on int8
    NHWC input read from stdin (one integer per value) and prints the int8
    output."""
    lines = [
        "#include <cstdint>",
        "#include <cstdio>",
        '#include "qaffine.hpp"',
        '#include "qconv2d.hpp"',
        '#include "qdense.hpp"',
        f'#include "{header}"',
        "",
        "typedef tinymind::Requantizer<int32_t, int8_t> Rq;",
        "static Rq makeRq(int32_t m, int32_t s, int32_t zp)",
        "{",
        "    Rq r;",
        "    r.multiplier = m;",
        "    r.shift = s;",
        "    r.zero_point = static_cast<int8_t>(zp);",
        "    r.qmin = -128;",
        "    r.qmax = 127;",
        "    return r;",
        "}",
        "",
        "int main()",
        "{",
    ]
    weight_layers = [l for l in layers if l.weight is not None]
    first = weight_layers[0]
    g = first.geometry
    in_size = (g["InputHeight"] * g["InputWidth"] * g["InputChannels"]) if first.op_type == "Conv" else g["NumInputs"]
    lines.append(f"    static int8_t buf0[{in_size}];")
    lines.append(f"    for (int i = 0; i < {in_size}; ++i)")
    lines.append("    {")
    lines.append("        int v;")
    lines.append("        if (std::scanf(\"%d\", &v) != 1) { return 2; }")
    lines.append("        buf0[i] = static_cast<int8_t>(v);")
    lines.append("    }")
    out_size = in_size
    for i, layer in enumerate(weight_layers):
        k = f"{namespace}::k{ti.sanitize(layer.name)}"
        g = layer.geometry
        if layer.op_type == "Conv":
            dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                    f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}, {g['NumFilters']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
            out_size = g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
            n_out = g["NumFilters"]
        else:
            dims = f"1, 1, {g['NumInputs']}, 1, 1, 1, 1, {g['NumOutputs']}"
            out_size = g["NumOutputs"]
            n_out = g["NumOutputs"]
        lines.append(f"    static int8_t buf{i + 1}[{out_size}];")
        bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
        if layer.per_channel:
            lines.append(f"    static Rq rq{i}[{n_out}];")
            lines.append(f"    for (int c = 0; c < {n_out}; ++c)")
            lines.append("    {")
            lines.append(f"        rq{i}[c] = makeRq({k}_Multipliers[c], {k}_Shifts[c], {k}_OutputZeroPoint);")
            lines.append("    }")
            lines.append(f"    tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, {dims}> layer{i};")
            lines.append(f"    layer{i}.requantizers = rq{i};")
        else:
            if layer.op_type == "Conv":
                lines.append(f"    tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, {dims}> layer{i};")
            else:
                lines.append(f"    tinymind::QDense<int8_t, int8_t, int32_t, int8_t, "
                             f"{g['NumInputs']}, {g['NumOutputs']}> layer{i};")
            lines.append(f"    layer{i}.requantizer = makeRq({k}_Multiplier, {k}_Shift, {k}_OutputZeroPoint);")
        lines.append(f"    layer{i}.weights = {k}_Weights;")
        lines.append(f"    layer{i}.biases = {bias};")
        lines.append(f"    layer{i}.input_zero_point = static_cast<int8_t>({k}_InputZeroPoint);")
        lines.append(f"    layer{i}.forward(buf{i}, buf{i + 1});")
    last = len(weight_layers)
    lines.append(f"    for (int i = 0; i < {out_size}; ++i)")
    lines.append("    {")
    lines.append(f"        std::printf(\"%d\\n\", static_cast<int>(buf{last}[i]));")
    lines.append("    }")
    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def compile_harness(layers, workdir, tag):
    header = os.path.join(workdir, f"{tag}_weights.hpp")
    ti.emit_weights_header(header, tag, layers)
    src = os.path.join(workdir, f"{tag}_harness.cpp")
    with open(src, "w") as f:
        f.write(harness_source(layers, tag, os.path.basename(header)))
    exe = os.path.join(workdir, f"{tag}_harness")
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + os.path.join(REPO, "include"), "-I" + workdir,
                    src, "-o", exe], check=True)
    return exe


def run_both(model_path, layers, exe, n_samples=24, seed=5, calibration_like=False):
    """Feed identical int8 inputs to ONNX Runtime and the tinymind build;
    return the int8 outputs of both as [n_samples, outputs] arrays.

    Inputs are uniform over the whole int8 range, or, with calibration_like,
    half-scale standard-normal values, which stay inside the ranges the
    standard-normal calibration data measured."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    first = [l for l in layers if l.weight is not None][0]
    s_in, zp_in = first.input_scale, first.input_zp
    last = [l for l in layers if l.weight is not None][-1]
    s_out, zp_out = last.output_scale, last.output_zp
    in_meta = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in in_meta.shape]
    rng = np.random.default_rng(seed)
    ref, got = [], []
    for _ in range(n_samples):
        if calibration_like:
            q_in = np.clip(np.rint(0.5 * rng.standard_normal(shape) / s_in) + zp_in, -128, 127).astype(np.int64)
        else:
            q_in = rng.integers(-128, 128, size=shape).astype(np.int64)
        x = ((q_in - zp_in) * s_in).astype(np.float32)
        y = sess.run(None, {in_meta.name: x})[0].reshape(-1)
        ref.append(np.rint(y / s_out).astype(np.int64) + zp_out)
        q_nhwc = np.transpose(q_in, (0, 2, 3, 1)) if q_in.ndim == 4 else q_in
        stdin = "\n".join(str(v) for v in q_nhwc.reshape(-1).tolist()) + "\n"
        out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        got.append(np.array([int(v) for v in out.split()], dtype=np.int64))
    return np.array(ref), np.array(got)


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_STACK, "needs torch, onnx and onnxruntime")
@unittest.skipIf(GXX is None, "needs g++")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_model(self, fmt, per_channel):
        torch.manual_seed(0)
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, fmt, per_channel, "convnet")
        layers = ti.parse_onnx_model(path)
        kinds = [l.op_type for l in layers]
        self.assertEqual(kinds, ["Conv", "Conv", "Dense", "Dense"],
                         f"{fmt}: every compute layer must be imported, got {kinds}")
        self.assertTrue(all(l.per_channel == per_channel for l in layers))
        self.assertIsNotNone(layers[2].bias, "the Linear's bias must be carried")
        self.assertIsNone(layers[3].bias)
        self.assertEqual(layers[0].geometry["KernelHeight"], 3)
        self.assertEqual(layers[0].geometry["KernelWidth"], 2)
        self.assertEqual(layers[0].weight.shape, (3, 3, 2, 2))   # OHWI
        self.assertEqual(layers[3].weight.shape, (5, 6))         # [out][in]
        tag = f"m_{fmt}_{int(per_channel)}"
        exe = compile_harness(layers, self.workdir, tag)
        ref, got = run_both(path, layers, exe)
        diff = np.abs(ref - got)
        exact = float(np.mean(diff == 0))
        print(f"\n  {fmt:9s} per_channel={per_channel!s:5s}: max |ort - tinymind| = {diff.max()} LSB, "
              f"{100 * exact:.1f}% exact over {ref.size} outputs")
        self.assertLessEqual(int(diff.max()), 1)
        self.assertGreater(exact, 0.9)
        self.assertGreater(len(np.unique(ref)), 4, "outputs must vary, or the comparison is empty")

    def test_qdq_per_tensor(self):
        self.check_model("QDQ", False)

    def test_qdq_per_channel(self):
        self.check_model("QDQ", True)

    def test_qoperator_per_tensor(self):
        self.check_model("QOperator", False)

    def test_qoperator_per_channel(self):
        self.check_model("QOperator", True)

    def test_matmul_add_bias_is_folded(self):
        """A MatMul followed by a bias Add (QLinearMatMul + QLinearAdd in
        QOperator form) becomes one dense layer with that bias."""
        from onnx import TensorProto, helper, numpy_helper
        rng = np.random.default_rng(3)
        w = rng.standard_normal((7, 4)).astype(np.float32)
        b = (rng.standard_normal(4) * 2.0).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["input", "W"], ["mm"], name="dense"),
             helper.make_node("Add", ["mm", "B"], ["out"], name="bias")],
            "mm_add",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 7])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
            [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        fp32 = os.path.join(self.workdir, "mm_add_fp32.onnx")
        onnx.save(model, fp32)
        for fmt in ("QDQ", "QOperator"):
            out = os.path.join(self.workdir, f"mm_add_{fmt}.onnx")
            quantize_static(fp32, out, Reader("input", (1, 7), 2),
                            quant_format=getattr(QuantFormat, fmt),
                            weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
            layers = ti.parse_onnx_model(out)
            self.assertEqual([l.op_type for l in layers], ["Dense"], fmt)
            self.assertIsNotNone(layers[0].bias, f"{fmt}: the Add's bias must be folded in")
            real_bias = layers[0].bias.astype(np.float64) * layers[0].input_scale * layers[0].weight_scale
            np.testing.assert_allclose(real_bias, b, atol=0.05)
            exe = compile_harness(layers, self.workdir, f"mm_add_{fmt}")
            # Calibration-like inputs: ONNX Runtime clamps the MatMul result
            # to its own calibrated range before adding the bias, and the
            # folded layer has no such intermediate clamp, so inputs far
            # outside the calibration distribution legitimately differ.
            ref, got = run_both(out, layers, exe, calibration_like=True)
            diff = np.abs(ref - got)
            print(f"\n  MatMul+Add {fmt:9s}: max |ort - tinymind| = {diff.max()} LSB")
            # QOperator requantizes twice (after the MatMul, then after the
            # Add); the folded layer rounds once, so allow one more LSB.
            self.assertLessEqual(int(diff.max()), 1 if fmt == "QDQ" else 2)

    def test_activation_records_carry_graph_quantization(self):
        class SigNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.f = nn.Linear(5, 3)

            def forward(self, x):
                return torch.sigmoid(self.f(x))
        for fmt in ("QDQ", "QOperator"):
            path = export_and_quantize(SigNet(), (1, 5), self.workdir, fmt, False, "signet")
            layers = ti.parse_onnx_model(path)
            self.assertEqual([l.op_type for l in layers], ["Dense", "Sigmoid"], fmt)
            dense, sig = layers
            self.assertEqual(sig.input_scale, dense.output_scale)
            self.assertEqual(sig.input_zp, dense.output_zp)
            self.assertGreater(sig.output_scale, 0.0)

    def test_unsupported_ops_are_refused(self):
        class PadPoolNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(2, 3, 3)

            def forward(self, x):
                return torch.nn.functional.max_pool2d(torch.relu(self.c(x)), 2, padding=1)

        class CeilPoolNet(PadPoolNet):
            def forward(self, x):
                return torch.nn.functional.avg_pool2d(self.c(x), 2, ceil_mode=True)

        class SubNet(PadPoolNet):
            def forward(self, x):
                h = self.c(x)
                return h - torch.relu(h)

        class AbsNet(PadPoolNet):
            def forward(self, x):
                return torch.abs(self.c(x))
        # (PadPoolNet's padded max pool is imported now; see
        # GraphModels.test_padded_pools.)
        # (A ceil_mode max pool, and an average pool with count_include_pad=0,
        # are imported; see GraphModels.test_ceil_mode_pools.) SubNet's Sub
        # is imported when a quantized layer follows it (see
        # GraphModels.test_elementwise_ops); as the model's output, ONNX
        # Runtime leaves it unquantized.
        for net, needle in ((CeilPoolNet, "ceil_mode average pooling with count_include_pad=1"),
                            (SubNet, "not quantized"),
                            (AbsNet, "unsupported ONNX op")):
            for fmt in ("QDQ", "QOperator"):
                path = export_and_quantize(net(), INPUT_SHAPE, self.workdir, fmt, False, net.__name__)
                with self.assertRaisesRegex(ValueError, needle, msg=f"{net.__name__} {fmt}"):
                    ti.parse_onnx_model(path)

    def test_mismatched_groups_are_refused(self):
        """Grouped and depth-multiplier convolutions are imported (see
        GraphModels.test_dilated_and_grouped_convs); weights whose group
        layout does not divide the channels are not."""
        torch.manual_seed(0)
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", False, "gbad")
        m = onnx.load(path)
        for node in m.graph.node:
            if node.op_type == "Conv":
                node.attribute.append(onnx.helper.make_attribute("group", 3))
                break
        bad = os.path.join(self.workdir, "gbad_group3.onnx")
        onnx.save(m, bad)
        with self.assertRaisesRegex(ValueError, "group"):
            ti.parse_onnx_model(bad)

    def test_uint8_is_refused(self):
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", False, "u8",
                                   activation_type=QuantType.QUInt8, weight_type=QuantType.QUInt8)
        with self.assertRaisesRegex(ValueError, "uint8"):
            ti.parse_onnx_model(path)


if HAVE_STACK:
    class ResNetish(nn.Module):
        """Conv 3x3 (padding 1) + ReLU -> MaxPool 2x2 -> a residual block
        (depthwise Conv 3x3 + ReLU -> pointwise Conv, added to the block's
        input) -> AvgPool 2x2 -> global average pool -> Linear [-> Softmax].
        Unequal channel counts and a 2x6 input after pooling catch a wrong
        depthwise layout, swapped Add operands and a wrong pooling window."""

        def __init__(self, softmax):
            super().__init__()
            self.softmax = softmax
            self.c1 = nn.Conv2d(2, 5, 3, padding=1)
            self.dw = nn.Conv2d(5, 5, 3, padding=1, groups=5)
            self.pw = nn.Conv2d(5, 5, 1)
            self.f = nn.Linear(5, 4)
            with torch.no_grad():
                for p in self.parameters():
                    p.mul_(2.0)

        def forward(self, x):
            h = torch.nn.functional.max_pool2d(torch.relu(self.c1(x)), 2)
            h = h + self.pw(torch.relu(self.dw(h)))
            h = torch.nn.functional.avg_pool2d(h, 2)
            h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
            y = self.f(h)
            return torch.softmax(y, dim=1) if self.softmax else y

    GRAPH_INPUT_SHAPE = (1, 2, 8, 24)

    class PaddedPools(nn.Module):
        """ResNet's padded 3x3 / 2 max pool, a padded 3x3 / 1 average pool
        that averages its input taps only (count_include_pad=False, ONNX's
        default), one that counts the padding (count_include_pad=True), and
        odd sizes, so border windows of every kind occur."""

        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(2, 6, 3, padding=1)
            self.pw = nn.Conv2d(6, 6, 1)
            self.f = nn.Linear(6, 4)

        def forward(self, x):
            h = torch.relu(self.c1(x))
            h = torch.nn.functional.max_pool2d(h, 3, 2, 1)
            h = torch.nn.functional.avg_pool2d(h, 3, 1, 1, count_include_pad=False)
            h = torch.relu(self.pw(h))
            h = torch.nn.functional.avg_pool2d(h, 3, 2, 1, count_include_pad=True)
            h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
            return self.f(h)

    PADDED_INPUT_SHAPE = (1, 2, 9, 14)

    class SqueezeExcite(nn.Module):
        """A MobileNetV3 block and a YOLO-style concatenation: hard-swish, a
        squeeze-excite gate (global pool, 1x1 convolutions, hard-sigmoid,
        a [1, C, 1, 1] x [1, C, H, W] broadcast Mul), an element-wise Mul,
        a Mul by a constant, and a Concat of three branches."""

        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 8, 3, padding=1)
            self.a = nn.Conv2d(8, 4, 1)
            self.b = nn.Conv2d(4, 8, 1)
            self.z = nn.Conv2d(3, 6, 1)
            self.u = nn.Conv2d(3, 5, 1)
            self.v = nn.Conv2d(3, 5, 1)
            self.f = nn.Linear(19, 4)
            self.register_buffer("k", torch.tensor(0.75))

        def forward(self, x):
            y = nn.functional.hardswish(self.c(x))
            g = nn.functional.adaptive_avg_pool2d(y, 1)
            g = nn.functional.hardsigmoid(self.b(torch.relu(self.a(g))))
            y = y * g
            w = self.u(x) * self.v(x) * self.k
            y = torch.cat([y, self.z(x), w], 1)
            return self.f(nn.functional.adaptive_avg_pool2d(y, 1).flatten(1))

    SE_INPUT_SHAPE = (1, 3, 8, 7)

    class Transposed(nn.Module):
        """Transposed convolutions: a 3x3 at stride 2 with padding 1 and
        output_padding 1 (exact 2x upsampling), a 2x2 at stride 2, and a
        3x3 at strides 1 and 2 with no padding."""

        def __init__(self):
            super().__init__()
            self.a = nn.ConvTranspose2d(3, 6, 3, stride=2, padding=1, output_padding=1)
            self.b = nn.ConvTranspose2d(6, 4, 2, stride=2)
            self.c = nn.ConvTranspose2d(4, 5, 3, stride=(1, 2))
            self.f = nn.Linear(5, 3)

        def forward(self, x):
            h = torch.relu(self.a(x))
            h = torch.relu(self.b(h))
            h = self.c(h)
            return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))

    class DilatedGrouped(nn.Module):
        """A dilated 3x3 convolution, a grouped one (4 groups), a depthwise
        one with depth multiplier 2 and a dilated depthwise one."""

        def __init__(self):
            super().__init__()
            self.d = nn.Conv2d(3, 8, 3, padding=2, dilation=2)
            self.g = nn.Conv2d(8, 8, 3, padding=1, groups=4)
            self.m = nn.Conv2d(8, 16, 3, padding=1, groups=8)
            self.dd = nn.Conv2d(16, 16, 3, padding=(2, 3), dilation=(2, 3), groups=16)
            self.f = nn.Linear(16, 4)

        def forward(self, x):
            h = torch.relu(self.d(x))
            h = torch.relu(self.g(h))
            h = torch.relu(self.m(h))
            h = torch.relu(self.dd(h))
            return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))

    class CeilPools(nn.Module):
        """ceil_mode pooling over odd sizes, so the last window runs past the
        input: a 3x3 / 2 max pool, and a padded 3x3 / 2 average pool that
        averages its input taps only (count_include_pad=False)."""

        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(2, 6, 3, padding=1)
            self.pw = nn.Conv2d(6, 6, 1)
            self.f = nn.Linear(6, 4)

        def forward(self, x):
            h = torch.relu(self.c(x))
            h = nn.functional.max_pool2d(h, 3, 2, ceil_mode=True)
            h = nn.functional.avg_pool2d(h, 3, 2, 1, ceil_mode=True, count_include_pad=False)
            h = torch.relu(self.pw(h))
            return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))

    class BroadcastAdds(nn.Module):
        """Adds with a constant or broadcast operand: a per-channel
        [1, C, 1, 1] parameter, a scalar constant, and a pooled [1, C, 1, 1]
        activation added to the map it came from (broadcast operand first)."""

        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 6, 3, padding=1)
            self.shift = nn.Parameter(torch.linspace(-0.6, 0.9, 6).reshape(1, 6, 1, 1))
            self.pw = nn.Conv2d(6, 6, 1)
            self.f = nn.Linear(6, 4)

        def forward(self, x):
            h = self.c(x) + self.shift
            h = torch.relu(h) + 0.5
            h = self.pw(h)
            h = nn.functional.adaptive_avg_pool2d(h, 1) + h
            return self.f(nn.functional.adaptive_avg_pool2d(torch.relu(h), 1).flatten(1))

    class LayoutOps(nn.Module):
        """The ops that move values: a pad of H and W, then of the channels
        (both exported by torch as shape arithmetic the importer folds), a
        nearest resize to a size (more shape arithmetic), a bilinear 2x
        resize (QDQ only), a channel split recombined in reverse, a slice
        along H and a transpose of H and W."""

        def __init__(self, bilinear):
            super().__init__()
            self.bilinear = bilinear
            self.a = nn.Conv2d(3, 6, 3, padding=1)
            self.c = nn.ModuleList([nn.Conv2d(6, 6, 1), nn.Conv2d(6, 6, 1), nn.Conv2d(6, 6, 1),
                                    nn.Conv2d(6, 6, 3)])
            self.f = nn.LazyLinear(5)

        def forward(self, x):
            h = nn.functional.pad(self.a(x), (1, 2, 0, 1))
            h = self.c[0](nn.functional.pad(h, (0, 0, 0, 0, 1, 1))[:, 1:7])
            h = nn.functional.interpolate(h, size=(13, 6), mode="nearest")
            if self.bilinear:
                h = nn.functional.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = self.c[1](torch.cat(torch.split(h, [2, 4], dim=1)[::-1], 1))
            h = self.c[2](h[:, :, 2:11, :].permute(0, 1, 3, 2))
            return self.f(self.c[3](h).flatten(1))

    class AttentionReduce(nn.Module):
        """MatMul of two activations, as attention scores (q @ k^T over
        each channel's H x W map, with an explicit transpose), a second
        MatMul against a one-channel map broadcast over the channels, and a
        ReduceMax over H and W (ONNX Runtime leaves it in float and
        quantizes the result onto a grid of its own)."""

        def __init__(self):
            super().__init__()
            self.q = nn.Conv2d(3, 4, 3, padding=1)
            self.k = nn.Conv2d(3, 4, 1)
            self.v = nn.Conv2d(3, 1, 1)
            self.c = nn.Conv2d(4, 6, 1)
            self.f = nn.Linear(6, 5)

        def forward(self, x):
            s = self.q(x) @ self.k(x).transpose(2, 3)
            s = s @ self.v(x)
            h = self.c(s).amax(dim=(2, 3), keepdim=True)
            return self.f(h.flatten(1))

    class ElementwiseOps(nn.Module):
        """The element-wise ops ONNX Runtime leaves in float (Sub, Max, Min,
        PRelu), each between DequantizeLinear inputs and the QuantizeLinear
        of the convolution after it, and LeakyRelu, which it quantizes.
        part 0: a Sub of two maps on different grids, then a Max whose
        operands are both on other grids than its output. part 1: a Min with
        a per-channel constant, a Sub of a scalar (a table) and a
        per-channel PRelu. part 2: a broadcast [1, C, 1, 1] minuend and a
        Sub of a per-channel constant."""

        def __init__(self, part):
            super().__init__()
            self.part = part
            self.a = nn.Conv2d(3, 6, 3, padding=1)
            self.b = nn.Conv2d(3, 6, 3, padding=1)
            self.k = nn.Parameter(torch.linspace(-0.5, 0.8, 6).reshape(1, 6, 1, 1))
            self.p = nn.PReLU(6)
            self.c = nn.ModuleList([nn.Conv2d(6, 6, 1) for _ in range(3)])
            self.f = nn.Linear(6 * 8 * 7, 5)

        def forward(self, x):
            a = self.a(x)
            if self.part == 0:
                b = self.b(x)
                h = self.c[0](a - b)
                h = self.c[1](torch.maximum(h, nn.functional.leaky_relu(b, 0.2)))
            elif self.part == 1:
                h = self.c[0](torch.minimum(a, self.k))
                h = self.c[1](h - 0.25)
                h = self.c[2](self.p(h))
            else:
                h = self.c[0](nn.functional.adaptive_avg_pool2d(a, 1) - a)
                h = self.c[1](h - self.k)
            return self.f(h.flatten(1))

    class FlatOps(nn.Module):
        """Element-wise ops with one constant for each value of a flattened
        [C, H, W] map, which tinymind holds in H, W, C order. part 0: Add and
        Mul. part 1: Sub, both ways round. part 2: Max and Min. part 3: a
        PRelu, and an Add of two flattened maps."""

        def __init__(self, part):
            super().__init__()
            self.part = part
            self.a = nn.Conv2d(3, 6, 3, padding=1)
            self.b = nn.Conv2d(3, 6, 1)
            n = 6 * 8 * 7
            self.k = nn.Parameter(torch.linspace(-1.5, 2.0, n).reshape(1, n))
            self.m = nn.Parameter(torch.linspace(0.1, 1.5, n).reshape(1, n))
            self.f = nn.Linear(n, 5)

        def forward(self, x):
            # ONNX Runtime quantizes LeakyRelu, so it separates two ops that
            # it leaves in float; it keeps the map's order.
            leaky = nn.functional.leaky_relu
            h = self.a(x).flatten(1)
            if self.part == 0:
                h = (h + self.k) * self.m
            elif self.part == 1:
                h = self.m - leaky(h - self.k, 0.5)
            elif self.part == 2:
                h = torch.minimum(leaky(torch.maximum(h, self.k), 0.5), self.m)
            else:
                h = torch.prelu(h, self.m.reshape(-1)) + self.b(x).flatten(1)
            return self.f(h)

def _out_size(layer, sizes):
    g = layer.geometry
    if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
        return g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
    if layer.op_type == "MaxPool":
        return g["OutputHeight"] * g["OutputWidth"] * g["InputChannels"]
    if layer.op_type == "Dense":
        return g["NumOutputs"]
    return sizes[layer.sources[0]]


def graph_harness_source(layers, namespace, header):
    """C++ program that runs every imported record, each reading the
    buffers its `sources` name, on int8 NHWC input from stdin, and prints the
    last layer's int8 output."""
    first = layers[0]
    g = first.geometry
    in_size = g["NumInputs"] if first.op_type == "Dense" else \
        g["InputHeight"] * g["InputWidth"] * g["InputChannels"]
    sizes = {-1: in_size}
    lines = [
        "#include <cstdint>",
        "#include <cstdio>",
        '#include "qaffine.hpp"',
        '#include "qactivations.hpp"',
        '#include "qadd.hpp"',
        '#include "qcalibration.hpp"',
        '#include "qconv2d.hpp"',
        '#include "qdense.hpp"',
        '#include "qdepthwiseconv2d.hpp"',
        '#include "qpool2d.hpp"',
        '#include "qsoftmax_fixedpoint.hpp"',
        f'#include "{header}"',
        "",
        "typedef tinymind::Requantizer<int32_t, int8_t> Rq;",
        "static Rq makeRq(int32_t m, int32_t s, int32_t zp)",
        "{",
        "    Rq r;",
        "    r.multiplier = m;",
        "    r.shift = s;",
        "    r.zero_point = static_cast<int8_t>(zp);",
        "    r.qmin = -128;",
        "    r.qmax = 127;",
        "    return r;",
        "}",
        "",
        "int main()",
        "{",
        f"    static int8_t bufin[{in_size}];",
        f"    for (int i = 0; i < {in_size}; ++i)",
        "    {",
        "        int v;",
        "        if (std::scanf(\"%d\", &v) != 1) { return 2; }",
        "        bufin[i] = static_cast<int8_t>(v);",
        "    }",
    ]

    def buf(j):
        return "bufin" if j < 0 else f"buf{j}"

    for i, layer in enumerate(layers):
        k = f"{namespace}::k{ti.sanitize(layer.name)}"
        g = layer.geometry
        n = _out_size(layer, sizes)
        sizes[i] = n
        x = buf(layer.sources[0])
        lines.append(f"    static int8_t buf{i}[{n}];")
        if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
            dims = (f"{g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, {g['KernelHeight']}, "
                    f"{g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}")
            pads = f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}"
            bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
            if layer.op_type == "Conv":
                if layer.per_channel:
                    lines += [f"    static Rq rq{i}[{g['NumFilters']}];",
                              f"    for (int c = 0; c < {g['NumFilters']}; ++c) {{ rq{i}[c] = makeRq({k}_Multipliers[c], {k}_Shifts[c], {k}_OutputZeroPoint); }}",
                              f"    tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, {dims}, {g['NumFilters']}, {pads}> layer{i};",
                              f"    layer{i}.requantizers = rq{i};"]
                else:
                    lines += [f"    tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, {dims}, {g['NumFilters']}, {pads}> layer{i};",
                              f"    layer{i}.requantizer = makeRq({k}_Multiplier, {k}_Shift, {k}_OutputZeroPoint);"]
            else:
                m = f"{k}_Multipliers[c], {k}_Shifts[c]" if layer.per_channel else f"{k}_Multiplier, {k}_Shift"
                lines += [f"    static Rq rq{i}[{g['NumFilters']}];",
                          f"    for (int c = 0; c < {g['NumFilters']}; ++c) {{ rq{i}[c] = makeRq({m}, {k}_OutputZeroPoint); }}",
                          f"    tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, {dims}, {pads}> layer{i};",
                          f"    layer{i}.requantizers = rq{i};"]
            lines += [f"    layer{i}.weights = {k}_Weights;",
                      f"    layer{i}.biases = {bias};",
                      f"    layer{i}.input_zero_point = static_cast<int8_t>({k}_InputZeroPoint);",
                      f"    layer{i}.forward({x}, buf{i});"]
        elif layer.op_type == "Dense":
            if layer.per_channel:
                lines += [f"    static Rq rq{i}[{g['NumOutputs']}];",
                          f"    for (int c = 0; c < {g['NumOutputs']}; ++c) {{ rq{i}[c] = makeRq({k}_Multipliers[c], {k}_Shifts[c], {k}_OutputZeroPoint); }}",
                          f"    tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, {g['NumInputs']}, 1, 1, 1, 1, {g['NumOutputs']}> layer{i};",
                          f"    layer{i}.requantizers = rq{i};"]
            else:
                lines += [f"    tinymind::QDense<int8_t, int8_t, int32_t, int8_t, {g['NumInputs']}, {g['NumOutputs']}> layer{i};",
                          f"    layer{i}.requantizer = makeRq({k}_Multiplier, {k}_Shift, {k}_OutputZeroPoint);"]
            bias = f"{k}_Biases" if layer.bias is not None else "nullptr"
            lines += [f"    layer{i}.weights = {k}_Weights;",
                      f"    layer{i}.biases = {bias};",
                      f"    layer{i}.input_zero_point = static_cast<int8_t>({k}_InputZeroPoint);",
                      f"    layer{i}.forward({x}, buf{i});"]
        elif layer.op_type == "MaxPool":
            lines += [f"    tinymind::QMaxPool2D<int8_t, {g['InputHeight']}, {g['InputWidth']}, {g['InputChannels']}, "
                      f"{g['KernelHeight']}, {g['KernelWidth']}, {g['StrideH']}, {g['StrideW']}> layer{i};",
                      f"    layer{i}.forward({x}, buf{i});"]
        elif layer.op_type == "Add":
            lines += [f"    const tinymind::QAddParams p{i} = tinymind::buildQAddParams({k}_InputScale, {k}_InputBScale, {k}_OutputScale);",
                      f"    tinymind::QAdd<int8_t, int8_t, int8_t, {n}> layer{i};",
                      f"    layer{i}.input_a_zero_point = static_cast<int8_t>({k}_InputZeroPoint);",
                      f"    layer{i}.input_b_zero_point = static_cast<int8_t>({k}_InputBZeroPoint);",
                      f"    layer{i}.left_shift = p{i}.left_shift;",
                      f"    layer{i}.input_a_multiplier = p{i}.input_a_multiplier;",
                      f"    layer{i}.input_a_shift = p{i}.input_a_shift;",
                      f"    layer{i}.input_b_multiplier = p{i}.input_b_multiplier;",
                      f"    layer{i}.input_b_shift = p{i}.input_b_shift;",
                      f"    layer{i}.output_requantizer = makeRq(p{i}.output_multiplier, p{i}.output_shift, {k}_OutputZeroPoint);",
                      f"    layer{i}.forward({x}, {buf(layer.sources[1])}, buf{i});"]
        elif layer.op_type == "Softmax":
            lines += [f"    int32_t mult{i} = 0, left{i} = 0, diff{i} = 0;",
                      f"    tinymind::buildQSoftmaxFixedPointParams({k}_InputScale, 1.0, mult{i}, left{i}, diff{i});",
                      f"    const tinymind::QSoftmaxFixedPoint1D<1, {n}> layer{i} = {{mult{i}, left{i}, diff{i}}};",
                      f"    layer{i}.forward({x}, buf{i});"]
        elif layer.op_type in ("Sigmoid", "Tanh"):
            lines += [f"    static int8_t lut{i}[256];",
                      f"    tinymind::buildQ{layer.op_type}LUT({k}_InputScale, {k}_InputZeroPoint, {k}_OutputScale, {k}_OutputZeroPoint, lut{i});",
                      f"    for (int j = 0; j < {n}; ++j) {{ buf{i}[j] = tinymind::qApplyLUT({x}[j], lut{i}); }}"]
        else:
            raise ValueError(f"no harness wiring for {layer.op_type}")
    last = len(layers) - 1
    lines += [f"    for (int i = 0; i < {sizes[last]}; ++i)",
              "    {",
              f"        std::printf(\"%d\\n\", static_cast<int>(buf{last}[i]));",
              "    }",
              "    return 0;",
              "}"]
    return "\n".join(lines) + "\n"


def compile_graph_harness(layers, workdir, tag):
    header = os.path.join(workdir, f"{tag}_weights.hpp")
    ti.emit_weights_header(header, tag, layers)
    src = os.path.join(workdir, f"{tag}_graph.cpp")
    with open(src, "w") as f:
        f.write(graph_harness_source(layers, tag, os.path.basename(header)))
    exe = os.path.join(workdir, f"{tag}_graph")
    # The calibration helpers (buildQAddParams, the LUT and softmax builders)
    # are host-side: they need the float and std switches.
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + os.path.join(REPO, "include"), "-I" + workdir,
                    src, "-o", exe], check=True)
    return exe


def run_graph(model_path, layers, exe, n_samples=24, seed=5):
    """ONNX Runtime's float output and tinymind's int8 output on the same
    int8 inputs (in the first layer's input grid), half of them uniform
    over int8, half calibration-like."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    s_in, zp_in = layers[0].input_scale, layers[0].input_zp
    in_meta = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in in_meta.shape]
    rng = np.random.default_rng(seed)
    ref, got = [], []
    for i in range(n_samples):
        if i % 2:
            q_in = np.clip(np.rint(0.5 * rng.standard_normal(shape) / s_in) + zp_in, -128, 127).astype(np.int64)
        else:
            q_in = rng.integers(-128, 128, size=shape).astype(np.int64)
        x = ((q_in - zp_in) * s_in).astype(np.float32)
        # Channels last, as tinymind holds maps.
        ref.append(np.moveaxis(sess.run(None, {in_meta.name: x})[0], 1, -1).reshape(-1))
        stdin = "\n".join(str(v) for v in np.moveaxis(q_in, 1, -1).reshape(-1).tolist()) + "\n"
        out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        got.append(np.array([int(v) for v in out.split()], dtype=np.int64))
    return np.array(ref), np.array(got)


def ort_table(layer, op, **attributes):
    """ONNX Runtime's DequantizeLinear -> op -> QuantizeLinear on the
    record's grids, for every int8 input: the table the record must hold."""
    from onnx import TensorProto, helper, numpy_helper
    inits = [numpy_helper.from_array(np.array(layer.input_scale, np.float32), "si"),
             numpy_helper.from_array(np.array(layer.input_zp, np.int8), "zi"),
             numpy_helper.from_array(np.array(layer.output_scale, np.float32), "so"),
             numpy_helper.from_array(np.array(layer.output_zp, np.int8), "zo")]
    nodes = [helper.make_node("DequantizeLinear", ["x", "si", "zi"], ["xf"]),
             helper.make_node(op, ["xf"], ["yf"], **attributes),
             helper.make_node("QuantizeLinear", ["yf", "so", "zo"], ["y"])]
    graph = helper.make_graph(nodes, "table", [helper.make_tensor_value_info("x", TensorProto.INT8, [256])],
                              [helper.make_tensor_value_info("y", TensorProto.INT8, [256])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 9
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return [int(v) for v in sess.run(None, {"x": np.arange(-128, 128, dtype=np.int8)})[0]]


@unittest.skipUnless(HAVE_STACK, "needs torch, onnx and onnxruntime")
@unittest.skipIf(GXX is None, "needs g++")
class GraphModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, fmt, per_channel, softmax):
        torch.manual_seed(1)
        tag = f"res_{fmt}_{int(per_channel)}_{int(softmax)}"
        path = export_and_quantize(ResNetish(softmax), GRAPH_INPUT_SHAPE, self.workdir, fmt, per_channel, tag)
        layers = ti.parse_onnx_model(path)
        kinds = [l.op_type for l in layers]
        expected = ["Conv", "MaxPool", "DepthwiseConv", "Conv", "Add", "AveragePool", "AveragePool", "Dense"]
        self.assertEqual(kinds, expected + (["Softmax"] if softmax else []), f"{fmt}: {kinds}")
        self.assertEqual(layers[2].weight.shape, (5, 3, 3))       # [C][KH][KW]
        self.assertEqual(sorted(layers[4].sources), [1, 3])        # the residual
        self.assertEqual(layers[6].geometry["KernelHeight"], 2)    # global: the whole 2x6 map
        self.assertEqual(layers[6].geometry["KernelWidth"], 6)
        exe = compile_graph_harness(layers, self.workdir, tag)
        ref, got = run_graph(path, layers, exe)
        if softmax:
            # tinymind's softmax gives probabilities on the 1/256 grid (as
            # TFLite does); ONNX Runtime's QDQ output is on 1/255.
            diff = np.abs((got + 128) / 256.0 - ref)
            print(f"\n  residual {fmt:9s} per_channel={per_channel!s:5s} softmax: "
                  f"max |ort - tinymind| = {diff.max() * 256:.2f}/256")
            self.assertLessEqual(diff.max(), 3 / 256)
        else:
            last = layers[-1]
            q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
            diff = np.abs(q_ref - got)
            exact = float(np.mean(diff == 0))
            print(f"\n  residual {fmt:9s} per_channel={per_channel!s:5s}: max |ort - tinymind| = "
                  f"{diff.max()} LSB, {100 * exact:.1f}% exact over {got.size} outputs")
            # QOperator form runs QLinearAveragePool and QLinearAdd, which
            # match tinymind's integer layers to within a step. In QDQ form
            # ONNX Runtime averages in float and rounds ties to even, where
            # the integer layer rounds them away from zero: one output in
            # eight of a 2x2 pool, which the global pool and the dense layer
            # after it carry on.
            limit, share = (1, 0.9) if fmt == "QOperator" else (3, 0.5)
            self.assertLessEqual(int(diff.max()), limit)
            self.assertGreater(exact, share)
            self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")

    def test_qdq_per_tensor(self):
        self.check("QDQ", False, False)

    def test_qdq_per_channel(self):
        self.check("QDQ", True, False)

    def test_qoperator_per_tensor(self):
        self.check("QOperator", False, False)

    def test_qoperator_per_channel(self):
        self.check("QOperator", True, False)

    def test_softmax_qdq(self):
        self.check("QDQ", False, True)

    def test_softmax_qoperator(self):
        """QOperator's QLinearSoftmax."""
        self.check("QOperator", False, True)

    def check_padded(self, tag, edit_fp32=None, fmt="QDQ"):
        torch.manual_seed(3)
        path = export_and_quantize(PaddedPools(), PADDED_INPUT_SHAPE, self.workdir, fmt, True, tag,
                                   edit_fp32=edit_fp32)
        layers = ti.parse_onnx_model(path)
        exe, gen = compile_model(layers, self.workdir, tag)
        ref, got = run_graph(path, layers, exe)
        last = layers[-1]
        q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
        diff = np.abs(q_ref - got)
        print(f"\n  padded pools {tag}: max |ort - tinymind| = {diff.max()} LSB, "
              f"{100 * float(np.mean(diff == 0)):.1f}% exact over {got.size} outputs")
        # As for the residual model: ONNX Runtime averages in float and
        # rounds ties to even, the integer layers round them away from zero.
        self.assertLessEqual(int(diff.max()), 3)
        self.assertGreater(float(np.mean(diff == 0)), 0.5)
        self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")
        return layers

    def test_padded_pools(self):
        layers = self.check_padded("padpool")
        kinds = [l.op_type for l in layers]
        pools = [l for l in layers if l.op_type in ("MaxPool", "AvgPool2D", "AveragePool")]
        self.assertIn("MaxPool", kinds)
        self.assertTrue(any(l.geometry["PadTop"] for l in pools if l.op_type == "MaxPool"))
        # count_include_pad=False: QAvgPool2D's padded form (when the grid
        # holds), or a refusal; count_include_pad=True: the depthwise form
        # with zero-point padding.
        self.assertTrue(any(l.op_type == "AveragePool" and l.geometry["PadTop"] for l in pools))
        print("  padded pool records:", [(l.op_type, l.geometry.get("PadTop")) for l in pools])

    def test_auto_pad_same(self):
        """auto_pad=SAME_UPPER on the 3x3 convolution and SAME_LOWER on the
        3x3 / 2 max pool, set in the float graph in place of explicit pads:
        tinymind must compute what ONNX Runtime computes for that graph."""
        def edit(m):
            seen = set()
            for node in m.graph.node:
                if node.op_type in ("Conv", "MaxPool") and node.op_type not in seen:
                    seen.add(node.op_type)
                    for a in list(node.attribute):
                        if a.name == "pads":
                            node.attribute.remove(a)
                    node.attribute.append(onnx.helper.make_attribute(
                        "auto_pad", "SAME_UPPER" if node.op_type == "Conv" else "SAME_LOWER"))
            self.assertEqual(seen, {"Conv", "MaxPool"})
        layers = self.check_padded("autopad", edit_fp32=edit)
        conv = next(l for l in layers if l.op_type == "Conv")
        self.assertEqual([conv.geometry[k] for k in ("PadTop", "PadLeft", "PadBottom", "PadRight")], [1, 1, 1, 1])
        pool = next(l for l in layers if l.op_type == "MaxPool")
        # 3x3 / 2 over 9 rows needs 2 rows of padding, one each side; over
        # 14 columns it needs 1, which SAME_LOWER puts first.
        g = pool.geometry
        self.assertEqual((g["OutputHeight"], g["OutputWidth"]), (5, 7))
        self.assertEqual([g[k] for k in ("PadTop", "PadBottom", "PadLeft", "PadRight")], [1, 1, 1, 0])

    def test_squeeze_excite_and_concat(self):
        """QDQ and QOperator at opset 13 (hard-swish exported as x *
        HardSigmoid(x)) and QDQ at opset 14 (a HardSwish op): within 2 LSB
        of ONNX Runtime, which multiplies and averages in float."""
        for k, (fmt, opset) in enumerate((("QDQ", 13), ("QOperator", 13), ("QDQ", 14))):
            torch.manual_seed(7)
            tag = f"se_{fmt}_{opset}"
            path = export_and_quantize(SqueezeExcite(), SE_INPUT_SHAPE, self.workdir, fmt, True, tag, opset=opset)
            layers = ti.parse_onnx_model(path)
            kinds = [l.op_type for l in layers]
            self.assertIn("Concat", kinds)
            self.assertIn("HardSigmoid", kinds)
            if opset == 14 and fmt == "QDQ":
                self.assertIn("HardSwish", kinds)
            muls = [l for l in layers if l.op_type == "Mul"]
            self.assertTrue(any(1 < l.geometry["BroadcastSize"] < l.geometry["Size"] for l in muls), kinds)
            self.assertTrue(any(l.weight is not None for l in muls), "a Mul by a constant")
            self.assertEqual(len(next(l for l in layers if l.op_type == "Concat").sources), 3)
            exe, _ = compile_model(layers, self.workdir, tag)
            exe_b, _, blob = compile_blob_model(layers, self.workdir, tag + "_b")
            ref, got = run_graph(path, layers, exe)
            last = layers[-1]
            q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
            diff = np.abs(q_ref - got)
            print(f"\n  squeeze-excite {fmt} opset {opset}: max |ort - tinymind| = {diff.max()} LSB, "
                  f"{100 * float(np.mean(diff == 0)):.1f}% exact over {got.size} outputs")
            self.assertLessEqual(int(diff.max()), 2)
            self.assertGreater(float(np.mean(diff == 0)), 0.5)
            self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")
            qs = nhwc_inputs(SE_INPUT_SHAPE, layers[0])
            np.testing.assert_array_equal(run_blob(exe_b, blob, qs), run_exes([exe], qs)[0])

    def check_against_ort(self, net, shape, tag, fmt="QDQ"):
        path = export_and_quantize(net, shape, self.workdir, fmt, True, tag)
        layers = ti.parse_onnx_model(path)
        exe, _ = compile_model(layers, self.workdir, tag)
        exe_b, _, blob = compile_blob_model(layers, self.workdir, tag + "_b")
        ref, got = run_graph(path, layers, exe)
        last = layers[-1]
        q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
        diff = np.abs(q_ref - got)
        print(f"\n  {tag}: max |ort - tinymind| = {diff.max()} LSB, "
              f"{100 * float(np.mean(diff == 0)):.1f}% exact over {got.size} outputs")
        self.assertLessEqual(int(diff.max()), 2)
        self.assertGreater(float(np.mean(diff == 0)), 0.5)
        self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")
        qs = nhwc_inputs(shape, layers[0])
        np.testing.assert_array_equal(run_blob(exe_b, blob, qs), run_exes([exe], qs)[0])
        return layers

    def test_gelu(self):
        """GELU, exact and with the tanh approximation, exported as a Gelu op
        (opset 20) in QDQ and QOperator form: each record's table equals
        ONNX Runtime's DequantizeLinear -> Gelu -> QuantizeLinear for every
        int8 input, and the model is within 2 LSB of ONNX Runtime. At opset
        17 torch exports GELU as Erf or Tanh arithmetic, which is refused."""
        class GeluNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(2, 6, 3)
                self.b = nn.Conv2d(6, 4, 3)
                self.c = nn.Conv2d(4, 4, 1)
                self.fc = nn.Linear(4 * 4 * 4, 5)

            def forward(self, x):
                # ONNX Runtime leaves an activation feeding a Flatten
                # unquantized, so each GELU feeds a convolution.
                y = nn.functional.gelu(self.a(x))
                y = nn.functional.gelu(self.b(y), approximate="tanh")
                return self.fc(torch.flatten(self.c(y), 1))

        shape = (1, 2, 8, 8)
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(3)
            tag = f"gelu_{fmt}"
            path = export_and_quantize(GeluNet(), shape, self.workdir, fmt, True, tag, opset=20)
            layers = ti.parse_onnx_model(path)
            gelus = [l for l in layers if l.op_type == "Gelu"]
            self.assertEqual(len(gelus), 2, [l.op_type for l in layers])
            for layer, approximate in zip(gelus, ("none", "tanh")):
                self.assertEqual(list(layer.lut), ort_table(layer, "Gelu", approximate=approximate),
                                 (fmt, approximate))
            exe, _ = compile_model(layers, self.workdir, tag)
            exe_b, _, blob = compile_blob_model(layers, self.workdir, tag + "_b")
            ref, got = run_graph(path, layers, exe)
            last = layers[-1]
            q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
            diff = np.abs(q_ref - got)
            print(f"\n  gelu {fmt}: max |ort - tinymind| = {diff.max()} LSB, "
                  f"{100 * float(np.mean(diff == 0)):.1f}% exact over {got.size} outputs")
            self.assertLessEqual(int(diff.max()), 2)
            self.assertGreater(float(np.mean(diff == 0)), 0.5)
            self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")
            qs = nhwc_inputs(shape, layers[0])
            np.testing.assert_array_equal(run_blob(exe_b, blob, qs), run_exes([exe], qs)[0])
        path = export_and_quantize(GeluNet(), shape, self.workdir, "QDQ", True, "gelu17", opset=17)
        with self.assertRaisesRegex(ValueError, "unsupported ONNX op (Erf|Div|Tanh|Mul|Pow)"):
            ti.parse_onnx_model(path)

    def test_elu(self):
        """ELU, which ONNX Runtime leaves in float between a DequantizeLinear
        and a QuantizeLinear, with alpha 1 and 0.5: each record's table
        equals ONNX Runtime's for every int8 input, and the model is within
        2 LSB of ONNX Runtime."""
        class EluNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(2, 6, 3)
                self.b = nn.Conv2d(6, 4, 3)
                self.c = nn.Conv2d(4, 4, 1)
                self.fc = nn.Linear(4 * 4 * 4, 5)

            def forward(self, x):
                y = nn.functional.elu(self.a(x))
                y = nn.functional.elu(self.b(y), alpha=0.5)
                return self.fc(torch.flatten(self.c(y), 1))

        shape = (1, 2, 8, 8)
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(4)
            tag = f"elu_{fmt}"
            path = export_and_quantize(EluNet(), shape, self.workdir, fmt, True, tag)
            layers = ti.parse_onnx_model(path)
            elus = [l for l in layers if l.op_type == "Elu"]
            self.assertEqual(len(elus), 2, [l.op_type for l in layers])
            for layer, alpha in zip(elus, (1.0, 0.5)):
                self.assertEqual(list(layer.lut), ort_table(layer, "Elu", alpha=alpha), (fmt, alpha))
            exe, _ = compile_model(layers, self.workdir, tag)
            ref, got = run_graph(path, layers, exe)
            last = layers[-1]
            q_ref = np.rint(ref / last.output_scale).astype(np.int64) + last.output_zp
            diff = np.abs(q_ref - got)
            print(f"\n  elu {fmt}: max |ort - tinymind| = {diff.max()} LSB, "
                  f"{100 * float(np.mean(diff == 0)):.1f}% exact over {got.size} outputs")
            self.assertLessEqual(int(diff.max()), 2)
            self.assertGreater(float(np.mean(diff == 0)), 0.5)
            self.assertGreater(len(np.unique(q_ref)), 8, "outputs must vary, or the comparison is empty")

    def test_elu_table_matches_onnx_runtime(self):
        """elu_lut on 200 random grids and alphas, for every int8 input."""
        rng = np.random.default_rng(45)
        for _ in range(200):
            grid = ti.OnnxQuantizedLayer(
                op_type="Elu", name="elu", input_name="x", output_name="y",
                input_scale=float(np.float32(10 ** rng.uniform(-3, 0))), input_zp=int(rng.integers(-128, 128)),
                output_scale=float(np.float32(10 ** rng.uniform(-3, -0.5))), output_zp=int(rng.integers(-128, 128)))
            alpha = float(np.float32(rng.uniform(0.1, 3.0)))
            self.assertEqual(ti.elu_lut(alpha, grid.input_scale, grid.input_zp, grid.output_scale, grid.output_zp),
                             ort_table(grid, "Elu", alpha=alpha), (alpha, grid))

    def test_dilated_and_grouped_convs(self):
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(6)
            layers = self.check_against_ort(DilatedGrouped(), PADDED_INPUT_SHAPE[:1] + (3,) + PADDED_INPUT_SHAPE[2:],
                                            f"dilgroup_{fmt}", fmt)
            kinds = {(l.geometry["DilationH"], l.geometry["DilationW"], l.geometry["Groups"])
                     for l in layers if "Groups" in l.geometry}
            self.assertEqual(kinds, {(2, 2, 1), (1, 1, 4), (1, 1, 8), (2, 3, 16)})

    def test_transposed_convolutions(self):
        """QDQ ConvTranspose against ONNX Runtime; QOperator leaves it in
        float (there is no QLinearConvTranspose), which is refused."""
        torch.manual_seed(7)
        layers = self.check_against_ort(Transposed(), (1, 3, 5, 4), "tconv_QDQ")
        shapes = [(l.geometry["OutputHeight"], l.geometry["OutputWidth"]) for l in layers
                  if l.op_type == "ConvTranspose"]
        self.assertEqual(shapes, [(10, 8), (20, 16), (22, 33)])
        torch.manual_seed(7)
        path = export_and_quantize(Transposed(), (1, 3, 5, 4), self.workdir, "QOperator", True, "tconv_qop")
        with self.assertRaises(ValueError):
            ti.parse_onnx_model(path)

    def test_ceil_mode_pools(self):
        torch.manual_seed(4)
        layers = self.check_against_ort(CeilPools(), PADDED_INPUT_SHAPE, "ceilpool")
        pools = [l for l in layers if l.op_type in ("MaxPool", "AvgPool2D")]
        self.assertEqual([l.op_type for l in pools], ["MaxPool", "AvgPool2D"])
        # 9 x 14 after the 3x3 convolution; the 3x3 / 2 max pool with ceil_mode
        # gives 4 x 7, its last column window one past the input.
        g = pools[0].geometry
        self.assertEqual((g["OutputHeight"], g["OutputWidth"]), (4, 7))
        self.assertEqual(g["PadRight"], 1)

    def test_broadcast_and_constant_adds(self):
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(5)
            layers = self.check_against_ort(BroadcastAdds(), SE_INPUT_SHAPE, f"bcadd_{fmt}", fmt)
            adds = [l for l in layers if l.op_type == "Add"]
            self.assertTrue(any(l.weight is not None and l.geometry["BroadcastSize"] == 6 for l in adds),
                            "a per-channel constant")
            self.assertTrue(any(l.weight is not None and l.geometry["BroadcastSize"] == 1 for l in adds),
                            "a scalar constant")
            self.assertTrue(any(l.weight is None and 1 < l.geometry.get("BroadcastSize", 0) < l.geometry["Size"]
                                for l in adds), "a broadcast activation")

    def test_elementwise_ops(self):
        counts = ({"Sub": 1, "Maximum": 1, "LeakyRelu": 1, "Lookup": 2},
                  {"Minimum": 1, "Lookup": 2, "PRelu": 1},
                  {"Sub": 2})
        for part, want in enumerate(counts):
            for fmt in ("QDQ", "QOperator"):
                torch.manual_seed(5)
                layers = self.check_against_ort(ElementwiseOps(part), SE_INPUT_SHAPE, f"elt{part}_{fmt}", fmt)
                kinds = [l.op_type for l in layers]
                for kind, count in want.items():
                    self.assertEqual(kinds.count(kind), count, f"part {part} {fmt} {kind}: {kinds}")
                if part == 0:
                    mx = layers[kinds.index("Maximum")]
                    self.assertEqual([layers[j].op_type for j in mx.sources], ["Lookup", "Lookup"])
                if part == 1:
                    mn = layers[kinds.index("Minimum")]
                    self.assertEqual((mn.input_scale, mn.input_zp), (mn.output_scale, mn.output_zp))
                    self.assertEqual(len(mn.weight), 6)
                if part == 2:
                    subs = [l for l in layers if l.op_type == "Sub"]
                    self.assertTrue(any(l.geometry.get("Reversed") for l in subs), "a broadcast minuend")
                    self.assertTrue(any(l.weight is not None and l.geometry["BroadcastSize"] == 6 for l in subs),
                                    "a per-channel constant")

    def test_reduce_mean_is_a_global_average_pool(self):
        """PyTorch's x.mean((2, 3)), with and without keepdim."""
        class MeanNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(3, 6, 3)
                self.g = nn.Conv2d(6, 6, 1)
                self.f = nn.Linear(6, 5)

            def forward(self, x):
                h = self.a(x)
                h = h * torch.sigmoid(self.g(h.mean((2, 3), keepdim=True)))
                return self.f(h.mean((-1, -2)))
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(5)
            layers = self.check_against_ort(MeanNet(), SE_INPUT_SHAPE, f"rmean_{fmt}", fmt)
            self.assertEqual([l.op_type for l in layers].count("AveragePool"), 2)

        class OtherAxis(nn.Module):
            def forward(self, x):
                return x.mean(2)
        path = export_and_quantize(OtherAxis(), SE_INPUT_SHAPE, self.workdir, "QDQ", True, "rmean_h")
        with self.assertRaisesRegex(ValueError, "ReduceMean over axes"):
            ti.parse_onnx_model(path)

    def test_activation_reads_the_input(self):
        """The input's size comes from the file: a table does not state it."""
        class First(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(3, 4, 1)
                self.f = nn.Linear(4 * 8 * 7, 5)

            def forward(self, x):
                return self.f(self.a(nn.functional.leaky_relu(x, 0.3)).flatten(1))
        self.check_against_ort(First(), SE_INPUT_SHAPE, "first_act")

    def test_constants_of_a_flattened_map(self):
        for part, want in enumerate(({"Add": 1, "Mul": 1}, {"Sub": 2}, {"Maximum": 1, "Minimum": 1},
                                     {"PRelu": 1, "Add": 1})):
            for fmt in ("QDQ", "QOperator"):
                torch.manual_seed(5)
                layers = self.check_against_ort(FlatOps(part), SE_INPUT_SHAPE, f"flat{part}_{fmt}", fmt)
                kinds = [l.op_type for l in layers]
                for kind, count in want.items():
                    self.assertEqual(kinds.count(kind), count, f"part {part} {fmt} {kind}: {kinds}")
                full = [l for l in layers if l.weight is not None and l.geometry.get("BroadcastSize") == 6 * 8 * 7]
                self.assertEqual(len(full), 1 if part == 3 else 2, "one constant for each value of the map")

    def test_one_dimensional_models(self):
        """PyTorch's Conv1d, MaxPool1d and AvgPool1d over [N, C, L]: maps of
        height 1, in L, C order."""
        class Blocks(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv1d(3, 8, 5, padding=2)
                self.dw = nn.Conv1d(8, 8, 3, groups=8, stride=2)
                self.c = nn.Conv1d(8, 12, 3, dilation=2, padding=2)
                self.scale = nn.Parameter(torch.rand(1, 12, 1) + 0.5)
                self.f = nn.Linear(12 * 10, 10)

            def forward(self, x):
                x = nn.functional.max_pool1d(torch.relu(self.dw(torch.relu(self.a(x)))), 2)
                return self.f((torch.relu(self.c(x)) * self.scale).flatten(1))

        class Residual(nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = nn.Conv1d(3, 8, 5, padding=2), nn.Conv1d(8, 8, 3, padding=1)
                self.slope = nn.PReLU(8)
                self.f = nn.Linear(8, 10)

            def forward(self, x):
                x = torch.relu(self.a(x))
                x = torch.relu(x + self.slope(self.b(x)))
                return self.f(nn.functional.adaptive_avg_pool1d(x, 1).squeeze(-1))

        class Mean(Residual):
            def forward(self, x):
                return self.f(torch.relu(self.b(torch.relu(self.a(x)))).mean(2))

        class Map(nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = nn.Conv1d(3, 8, 3, padding=1), nn.Conv1d(16, 5, 1)

            def forward(self, x):
                x = torch.relu(self.a(x))
                x = torch.cat([x[:, :, 2:9], x[:, :, 9:16]], 1)
                return self.b(nn.functional.avg_pool1d(x, 3, padding=1, stride=1, count_include_pad=True))

        for net, length in ((Blocks, 44), (Residual, 40), (Mean, 40), (Map, 21)):
            for fmt in ("QDQ", "QOperator"):
                if fmt == "QOperator" and net in (Residual, Map):
                    continue        # a float PRelu or Slice in QOperator form
                with self.subTest(net=net.__name__, fmt=fmt):
                    torch.manual_seed(3)
                    layers = self.check_against_ort(net(), (1, 3, length), f"one_d_{net.__name__}_{fmt}", fmt)
                    for layer in layers:
                        if layer.op_type in ("Conv", "DepthwiseConv"):
                            self.assertEqual((layer.geometry["InputHeight"], layer.geometry["KernelHeight"]), (1, 1))

        class Swap(Map):
            def forward(self, x):
                return torch.relu(self.a(x)).transpose(1, 2)
        path = export_and_quantize(Swap(), (1, 3, 21), self.workdir, "QDQ", False, "one_d_swap")
        with self.assertRaisesRegex(ValueError, r"Transpose of a \[N, C, L\] map is not supported"):
            ti.parse_onnx_model(path)

        class Reshaped(nn.Module):
            def __init__(self):
                super().__init__()
                self.f, self.c = nn.Linear(6, 12), nn.Conv1d(3, 2, 3)

            def forward(self, x):
                return self.c(self.f(x).view(1, 3, 4))
        path = export_and_quantize(Reshaped(), (1, 6), self.workdir, "QDQ", False, "one_d_reshaped")
        with self.assertRaisesRegex(ValueError, r"reads a tensor that is not a \[N, C, L\] map"):
            ti.parse_onnx_model(path)

    def test_several_inputs_or_outputs_are_refused(self):
        """Such a model was imported as one that reads its first input
        everywhere, and wrote only its last output."""
        class Two(nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = nn.Linear(6, 4), nn.Linear(4, 3)

            def forward(self, x):
                y = torch.relu(self.a(x))
                return self.b(y)
        path = export_and_quantize(Two(), (1, 6), self.workdir, "QDQ", False, "two_io")
        self.assertEqual(len(ti.parse_onnx_model(path)), 2)

        def edited(name, edit):
            m = onnx.load(path)
            edit(m)
            out = os.path.join(self.workdir, f"two_io_{name}.onnx")
            onnx.save(m, out)
            return out
        value = onnx.helper.make_tensor_value_info

        def second_input(m):
            m.graph.input.append(value("other", onnx.TensorProto.FLOAT, [1, 6]))

        def second_output(m):
            inner = next(n.output[0] for n in m.graph.node if n.op_type in ("Gemm", "MatMul"))
            m.graph.output.append(value(inner, onnx.TensorProto.FLOAT, [1, 4]))

        def inner_output(m):
            second_output(m)
            del m.graph.output[0]
        for name, edit, needle in (("in", second_input, "2 inputs"), ("out", second_output, "2 outputs"),
                                   ("inner", inner_output, "not written by its last layer")):
            with self.assertRaisesRegex(ValueError, needle, msg=name):
                ti.parse_onnx_model(edited(name, edit))

    def test_layer_names(self):
        """A torch.nn.Sequential's nodes are /0/Conv, /2/Gemm, ..., and no C++
        name starts with a digit; fc.1 and fc_1 are two layers."""
        net = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(4 * 9, 10))
        layers = self.check_against_ort(net, (1, 2, 6, 6), "sequential")
        self.assertEqual(layers[0].name, "layer_0_Conv")
        self.assertEqual(ti.sanitize("/\u00e9t\u00e9/1"), "t__1")
        self.assertEqual(ti.sanitize("//"), "layer")

        path = export_and_quantize(nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 10)),
                                   (1, 6), self.workdir, "QDQ", False, "same")
        m = onnx.load(path)
        for node, name in zip([n for n in m.graph.node if n.op_type in ("Gemm", "MatMul")], ("fc.1", "fc_1", "fc_1_2")):
            node.name = name
        same = os.path.join(self.workdir, "same_names.onnx")
        onnx.save(m, same)
        layers = ti.parse_onnx_model(same)
        self.assertEqual([l.name for l in layers if l.op_type == "Dense"], ["fc_1", "fc_1_3", "fc_1_2"])
        exe, _ = compile_model(layers, self.workdir, "same_names")
        ref, got = run_graph(same, layers, exe)
        q_ref = np.rint(ref / layers[-1].output_scale).astype(np.int64) + layers[-1].output_zp
        self.assertLessEqual(int(np.abs(q_ref - got).max()), 2)

    def test_generated_header_names_the_stack(self):
        """The largest band of padded rows, against the kernel's own."""
        net = nn.Sequential(nn.Conv2d(2, 6, 3, padding=1), nn.ReLU(), nn.Conv2d(6, 4, (5, 3), padding=(2, 1)))
        layers = ti.parse_onnx_model(export_and_quantize(net, (1, 2, 6, 7), self.workdir, "QDQ", False, "stack"))
        self.assertEqual(cg.largest_pad_band(layers, 1), (5 * (7 + 2) * 6, "layer_2_Conv"))
        self.assertEqual(cg.largest_pad_band(layers, 2)[0], 2 * 5 * (7 + 2) * 6)
        compile_model(layers, self.workdir, "stack")
        text = open(os.path.join(self.workdir, "stack_model.hpp")).read()
        self.assertIn("the padded rows of layer_2_Conv alone take 270 bytes", text)
        limit = ["-DTINYMIND_CONV_PAD_BAND_MAX_BYTES={}"]
        compile_model(layers, self.workdir, "stack_fits", extra=[limit[0].format(270)])
        with self.assertRaises(subprocess.CalledProcessError):
            compile_model(layers, self.workdir, "stack_over", extra=[limit[0].format(269)])

    def test_include_dir(self):
        """include_dir="tinymind": the model compiles with no include path
        that holds the headers' plain names."""
        net = nn.Sequential(nn.Conv2d(2, 3, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(48, 4))
        path = export_and_quantize(net, (1, 2, 4, 4), self.workdir, "QDQ", False, "incdir")
        only = os.path.join(self.workdir, "only_prefix")
        os.makedirs(only)
        os.symlink(os.path.join(REPO, "src", "tinymind"), os.path.join(only, "tinymind"))

        def syntax(include_dir):
            weights, model = (os.path.join(self.workdir, f"incdir_{kind}.hpp") for kind in ("w", "m"))
            cg.import_onnx_model_with_code(path, weights, model, "incdir", include_dir=include_dir)
            src = os.path.join(self.workdir, "incdir.cpp")
            with open(src, "w") as f:
                f.write('#include "incdir_m.hpp"\nint main() { return 0; }\n')
            return subprocess.run([GXX, "-std=c++14", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                                   "-DTINYMIND_ENABLE_QUANTIZATION=1", "-I" + only, src],
                                  capture_output=True, text=True)
        built = syntax("tinymind")
        self.assertEqual(built.returncode, 0, built.stderr)
        plain = syntax("")
        self.assertNotEqual(plain.returncode, 0)
        self.assertIn("No such file", plain.stderr)

    def test_window_larger_than_its_input(self):
        """PyTorch's ceil_mode can export a pool whose output ONNX Runtime
        makes empty."""
        from onnx import helper

        def pool(nodes, inits, x):
            nodes.append(helper.make_node("MaxPool", [x], ["p"], kernel_shape=[3, 1], strides=[3, 1]))
            return "p"
        for qop in (False, True):
            ti.parse_onnx_model(self.layout_graph("window_fits", [1, 2, 3, 4], pool, qop))
            with self.assertRaisesRegex(ValueError, "the output is empty"):
                ti.parse_onnx_model(self.layout_graph("window_large", [1, 2, 2, 4], pool, qop))

    def test_flattened_map_refusals(self):
        """What ONNX orders C, H, W and tinymind H, W, C must not leave the
        model, meet a tensor in another order or be reshaped by rows. Each
        is accepted when the two orders are the same."""
        from onnx import helper, numpy_helper

        def op(kind, *shape_of_target):
            def build(nodes, inits, x):
                if kind == "Flatten":
                    nodes.append(helper.make_node("Flatten", [x], ["f"], axis=1))
                elif kind == "Reshape":
                    inits.append(numpy_helper.from_array(np.array(shape_of_target, np.int64), "to"))
                    nodes.append(helper.make_node("Reshape", [x, "to"], ["f"]))
                return "f"
            return build

        flat = [("flatten", op("Flatten")), ("reshape", op("Reshape", 1, -1)), ("keep", op("Reshape", 0, -1))]
        for qop in (False, True):
            for name, build in flat:
                for shape in ([1, 3, 2, 2], [1, 3, 4, 1]):
                    with self.assertRaisesRegex(ValueError, "model output .* is a flattened", msg=name):
                        ti.parse_onnx_model(self.layout_graph("refuse_out", shape, build, qop))
                for shape in ([1, 1, 2, 4], [1, 5, 1, 1]):
                    ti.parse_onnx_model(self.layout_graph("accept_out", shape, build, qop))
            for target in ((3, 4), (3, -1), (-1, 4), (2, 6)):
                with self.assertRaisesRegex(ValueError, "not a flatten", msg=str(target)):
                    ti.parse_onnx_model(self.layout_graph("refuse_rows", [1, 3, 2, 2], op("Reshape", *target), qop))

        for kind in ("Add", "Sub", "Max"):
            class Mixed(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.a = nn.Conv2d(3, 6, 1)
                    self.d = nn.Linear(6 * 8 * 7, 6 * 8 * 7)
                    self.f = nn.Linear(6 * 8 * 7, 5)

                def forward(self, x):
                    h = self.a(x).flatten(1)
                    g = self.d(h)
                    return self.f(h + g if kind == "Add" else h - g if kind == "Sub" else torch.maximum(h, g))
            path = export_and_quantize(Mixed(), SE_INPUT_SHAPE, self.workdir, "QDQ", True, f"mixed_{kind}")
            with self.assertRaisesRegex(ValueError, "another order"):
                ti.parse_onnx_model(path)

    def test_dynamic_input_sizes(self):
        """A batch without a fixed size is 1; any other axis is refused."""
        from onnx import helper

        def relu(nodes, inits, x):
            nodes.append(helper.make_node("LeakyRelu", [x], ["r"], alpha=0.3))
            return "r"
        path = self.layout_graph("dynamic", [1, 3, 5, 6], relu, False)

        def loosened(axis, name):
            m = onnx.load(path)
            d = m.graph.input[0].type.tensor_type.shape.dim[axis]
            d.Clear()
            if name:
                d.dim_param = name
            out = os.path.join(self.workdir, f"dynamic_{axis}.onnx")
            onnx.save(m, out)
            return out
        for name in ("N", ""):
            self.assertEqual([l.op_type for l in ti.parse_onnx_model(loosened(0, name))],
                             [l.op_type for l in ti.parse_onnx_model(path)])
            for axis in (1, 2, 3):
                with self.assertRaisesRegex(ValueError, f"axis {axis} has no fixed size"):
                    ti.parse_onnx_model(loosened(axis, name))

    def qdq_graph(self, tag, body, outputs, domain_ops=False):
        """A float model of one [1, 1, 16, 16] input: x -> QuantizeLinear ->
        DequantizeLinear -> body, whose last tensor is quantized and
        dequantized to the output. body(nodes, inits, q) appends nodes; q(t,
        scale, zp) quantizes and dequantizes tensor t and returns the
        dequantized name. Returns the model's path and its output grid."""
        from onnx import TensorProto, helper, numpy_helper
        nodes, inits = [], []

        def q(t, scale, zp):
            k = len(inits)
            inits.append(numpy_helper.from_array(np.array(scale, np.float32), f"s{k}"))
            inits.append(numpy_helper.from_array(np.array(zp, np.int8), f"z{k}"))
            nodes.append(helper.make_node("QuantizeLinear", [t, f"s{k}", f"z{k}"], [f"{t}_q"]))
            nodes.append(helper.make_node("DequantizeLinear", [f"{t}_q", f"s{k}", f"z{k}"], [f"{t}_dq"]))
            return f"{t}_dq"
        x = q("input", 0.05, -3)
        y = body(nodes, inits, q, x)
        nodes.append(helper.make_node("Identity", [y], ["out"]))
        graph = helper.make_graph(nodes, tag, [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                                                              [1, 1, 16, 16])],
                                  [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 16, 16])],
                                  inits)
        opsets = [helper.make_opsetid("", 17)] + ([helper.make_opsetid("com.microsoft", 1)] if domain_ops else [])
        model = helper.make_model(graph, opset_imports=opsets)
        model.ir_version = 9
        path = os.path.join(self.workdir, f"{tag}.onnx")
        onnx.save(model, path)
        return path

    def run_all_int8(self, path, layers, tag):
        """ONNX Runtime's and the generated model's output, on the output
        grid, for the 256 int8 inputs."""
        exe, _ = compile_model(layers, self.workdir, tag)
        q_in = np.arange(-128, 128, dtype=np.int64).reshape(1, 1, 16, 16)
        x = ((q_in - layers[0].input_zp) * np.float32(layers[0].input_scale)).astype(np.float32)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        ref = sess.run(None, {"input": x})[0].reshape(-1)
        last = layers[-1]
        want = np.rint(ref / np.float32(last.output_scale)).astype(np.int64) + last.output_zp
        out = subprocess.run([exe], input="\n".join(str(v) for v in q_in.reshape(-1)) + "\n",
                             capture_output=True, text=True, check=True).stdout
        return want, np.array([int(v) for v in out.split()], dtype=np.int64)

    def test_table_and_compare_ops_are_exact(self):
        """LeakyRelu (fused by ONNX Runtime into QLinearLeakyRelu in QDQ
        form, written as one in QOperator form), a Max of two operands on
        other grids than its output, a Min with a scalar constant and a Sub
        of one: each is a table or a comparison on one grid, and the model
        equals ONNX Runtime for every int8 input. The LeakyRelu's grid
        (2^-4) and the Max's (2^-3) put half of the requantized values
        exactly halfway between two steps, where ONNX Runtime rounds to
        even."""
        from onnx import helper, numpy_helper

        def body(qop):
            def build(nodes, inits, q, x):
                if qop:
                    k = len(inits)
                    for name, v, dt in (("si", 0.05, np.float32), ("zi", -3, np.int8), ("so", 0.0625, np.float32),
                                        ("zo", -90, np.int8)):
                        inits.append(numpy_helper.from_array(np.array(v, dt), f"{name}{k}"))
                    xq = x.replace("_dq", "_q")
                    nodes.append(helper.make_node("QLinearLeakyRelu", [xq, f"si{k}", f"zi{k}", f"so{k}", f"zo{k}"],
                                                  ["leaky_q"], domain="com.microsoft", alpha=-0.35))
                    inits.append(numpy_helper.from_array(np.array(0.0625, np.float32), "sl"))
                    inits.append(numpy_helper.from_array(np.array(-90, np.int8), "zl"))
                    nodes.append(helper.make_node("DequantizeLinear", ["leaky_q", "sl", "zl"], ["leaky_dq"]))
                    leaky = "leaky_dq"
                else:
                    nodes.append(helper.make_node("LeakyRelu", [x], ["leaky"], alpha=-0.35))
                    leaky = q("leaky", 0.0625, -90)
                nodes.append(helper.make_node("Max", [x, leaky], ["max"]))
                m = q("max", 0.125, 17)
                inits.append(numpy_helper.from_array(np.array(4.1, np.float32), "k_min"))
                nodes.append(helper.make_node("Min", [m, "k_min"], ["min"]))
                n = q("min", 0.041, 6)
                inits.append(numpy_helper.from_array(np.array(0.37, np.float32), "k_sub"))
                nodes.append(helper.make_node("Sub", ["k_sub", n], ["sub"]))
                return q("sub", 0.047, -11)
            return build
        for qop in (False, True):
            tag = f"exact_elt_{int(qop)}"
            path = self.qdq_graph(tag, body(qop), None, domain_ops=qop)
            layers = ti.parse_onnx_model(path)
            self.assertEqual([l.op_type for l in layers],
                             ["LeakyRelu", "Lookup", "Lookup", "Maximum", "Lookup", "Minimum", "Lookup"], tag)
            want, got = self.run_all_int8(path, layers, tag)
            self.assertGreater(len(np.unique(want)), 30)
            np.testing.assert_array_equal(got, want, tag)

    def test_sub_and_prelu_track_onnx_runtime(self):
        """A Sub of two activations on different grids and a PRelu run
        TFLite's integer kernels: within one step of ONNX Runtime's float
        arithmetic for every int8 input, and mostly equal."""
        from onnx import helper, numpy_helper

        def build(nodes, inits, q, x):
            nodes.append(helper.make_node("LeakyRelu", [x], ["leaky"], alpha=0.3))
            leaky = q("leaky", 0.023, 40)
            nodes.append(helper.make_node("Sub", [x, leaky], ["sub"]))
            s = q("sub", 0.017, -5)
            inits.append(numpy_helper.from_array(np.array([0.21], np.float32), "slope"))
            nodes.append(helper.make_node("PRelu", [s, "slope"], ["prelu"]))
            return q("prelu", 0.013, 60)
        path = self.qdq_graph("sub_prelu", build, None)
        layers = ti.parse_onnx_model(path)
        self.assertEqual([l.op_type for l in layers], ["LeakyRelu", "Sub", "PRelu"])
        want, got = self.run_all_int8(path, layers, "sub_prelu")
        diff = np.abs(want - got)
        print(f"\n  Sub + PRelu: max |ort - tinymind| = {diff.max()} LSB, {100 * np.mean(diff == 0):.1f}% exact")
        self.assertLessEqual(int(diff.max()), 1)
        self.assertGreater(float(np.mean(diff == 0)), 0.9)
        self.assertGreater(len(np.unique(want)), 50)

    def test_layout_ops(self):
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(7)
            net = LayoutOps(bilinear=fmt == "QDQ")
            net(torch.zeros(SE_INPUT_SHAPE))
            layers = self.check_against_ort(net, SE_INPUT_SHAPE, f"layout_{fmt}", fmt)
            kinds = [l.op_type for l in layers]
            want = {"Pad": 2, "ResizeNearest": 1, "ResizeBilinear": int(fmt == "QDQ"), "Transpose": 1}
            for kind, count in want.items():
                self.assertEqual(kinds.count(kind), count, f"{fmt} {kind}: {kinds}")
            self.assertGreaterEqual(kinds.count("Slice"), 4, kinds)

    def test_matmul_and_reduce_max(self):
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(9)
            layers = self.check_against_ort(AttentionReduce(), (1, 3, 6, 5), f"attention_{fmt}", fmt)
            kinds = [l.op_type for l in layers]
            self.assertEqual(kinds.count("BatchMatMul"), 2, kinds)
            self.assertEqual(kinds.count("ReduceMax"), 1, kinds)
            broadcast = [l for l in layers if l.op_type == "BatchMatMul" and l.geometry["RhsBroadcast"]]
            self.assertEqual(len(broadcast), 1, "the one-channel operand")

    def layout_graph(self, tag, in_shape, build, qop, out_grid=None, quantize_output=True):
        """A model of one float input of in_shape, quantized to int8 at
        (0.05, -3), then the op build(nodes, inits, x) appends: in QDQ form
        (qop False) on the dequantized tensor, its result quantized onto
        out_grid (the input's by default) and dequantized; in QOperator
        form on the int8 tensor, its result dequantized. Returns the path."""
        from onnx import TensorProto, helper, numpy_helper
        s_in, z_in = 0.05, -3
        s_out, z_out = out_grid or (s_in, z_in)
        inits = [numpy_helper.from_array(np.array(s_in, np.float32), "s_in"),
                 numpy_helper.from_array(np.array(z_in, np.int8), "z_in"),
                 numpy_helper.from_array(np.array(s_out, np.float32), "s_out"),
                 numpy_helper.from_array(np.array(z_out, np.int8), "z_out")]
        nodes = [helper.make_node("QuantizeLinear", ["input", "s_in", "z_in"], ["xq"])]
        if not quantize_output:     # the op writes the output itself (ArgMax's indices)
            if not qop:
                nodes.append(helper.make_node("DequantizeLinear", ["xq", "s_in", "z_in"], ["xf"]))
            y = build(nodes, inits, "xq" if qop else "xf")
            nodes.append(helper.make_node("Identity", [y], ["out"]))
        elif qop:
            y = build(nodes, inits, "xq")
            nodes.append(helper.make_node("DequantizeLinear", [y, "s_in", "z_in"], ["out"]))
        else:
            nodes.append(helper.make_node("DequantizeLinear", ["xq", "s_in", "z_in"], ["xf"]))
            y = build(nodes, inits, "xf")
            nodes.append(helper.make_node("QuantizeLinear", [y, "s_out", "z_out"], ["yq"]))
            nodes.append(helper.make_node("DequantizeLinear", ["yq", "s_out", "z_out"], ["out"]))
        graph = helper.make_graph(nodes, tag, [helper.make_tensor_value_info("input", TensorProto.FLOAT, in_shape)],
                                  [helper.make_tensor_value_info(
                                      "out", TensorProto.FLOAT if quantize_output else TensorProto.INT64, None)],
                                  inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 9
        path = os.path.join(self.workdir, f"{tag}.onnx")
        onnx.save(model, path)
        return path

    def run_layout(self, path, tag, n_samples=6):
        """ONNX Runtime's output on the last layer's grid, in tinymind's
        memory order (NHWC for a 4-D result), and the generated model's, on
        random int8 inputs."""
        layers = ti.parse_onnx_model(path)
        exe, _ = compile_model(layers, self.workdir, tag)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        shape = [d.dim_value for d in onnx.load(path).graph.input[0].type.tensor_type.shape.dim]
        rng = np.random.default_rng(11)
        last = layers[-1]
        want, got = [], []
        for _ in range(n_samples):
            q_in = rng.integers(-128, 128, size=shape)
            x = ((q_in + 3) * np.float32(0.05)).astype(np.float32)
            ref = sess.run(None, {"input": x})[0]
            if ref.ndim == 4:
                ref = np.transpose(ref, (0, 2, 3, 1))
            want.append(np.rint(ref.reshape(-1) / np.float32(last.output_scale)).astype(np.int64) + last.output_zp)
            q_nhwc = np.transpose(q_in, (0, 2, 3, 1)) if q_in.ndim == 4 else q_in
            out = subprocess.run([exe], input="\n".join(str(v) for v in q_nhwc.reshape(-1)) + "\n",
                                 capture_output=True, text=True, check=True).stdout
            got.append(np.array([int(v) for v in out.split()], dtype=np.int64))
        return layers, np.concatenate(want), np.concatenate(got)

    def test_layout_ops_are_exact(self):
        """Pad, nearest Resize, Split, Slice and Transpose move int8 values
        without arithmetic, so the model equals ONNX Runtime for every
        input, in QDQ form and on the int8 tensor (QOperator form)."""
        from onnx import helper, numpy_helper

        def const(inits, name, values, dtype=np.int64):
            inits.append(numpy_helper.from_array(np.array(values, dtype), name))
            return name

        def pad(pads, value=None):
            def build(nodes, inits, x):
                ins = [x, const(inits, "pads", pads)]
                if value is not None:
                    ins.append(const(inits, "value", value, np.int8 if x == "xq" else np.float32))
                nodes.append(helper.make_node("Pad", ins, ["p"]))
                return "p"
            return build

        def split_reversed(axis, parts):
            def build(nodes, inits, x):
                outs = [f"s{k}" for k in range(len(parts))]
                nodes.append(helper.make_node("Split", [x, const(inits, "split", parts)], outs, axis=axis))
                if x == "xf":   # QDQ: each part quantized and dequantized on its way to the Concat
                    for o in outs:
                        nodes.append(helper.make_node("QuantizeLinear", [o, "s_in", "z_in"], [f"{o}_q"]))
                        nodes.append(helper.make_node("DequantizeLinear", [f"{o}_q", "s_in", "z_in"], [f"{o}_dq"]))
                    outs = [f"{o}_dq" for o in outs]
                nodes.append(helper.make_node("Concat", outs[::-1], ["c"], axis=axis))
                return "c"
            return build

        def split_one(axis, parts, k):
            def build(nodes, inits, x):
                outs = [f"s{j}" for j in range(len(parts))]
                nodes.append(helper.make_node("Split", [x, const(inits, "split", parts)], outs, axis=axis))
                return outs[k]
            return build

        def slice_(starts, ends, axes):
            def build(nodes, inits, x):
                nodes.append(helper.make_node("Slice", [x, const(inits, "st", starts), const(inits, "en", ends),
                                                        const(inits, "ax", axes)], ["sl"]))
                return "sl"
            return build

        def transpose(perm):
            def build(nodes, inits, x):
                nodes.append(helper.make_node("Transpose", [x], ["t"], perm=perm))
                return "t"
            return build
        shape = [1, 3, 5, 6]
        cases = [("pad_hw", pad([0, 0, 1, 2, 0, 0, 2, 1])),
                 ("pad_c", pad([0, 1, 0, 0, 0, 2, 0, 0])),
                 ("pad_value", pad([0, 0, 1, 1, 0, 0, 1, 1], 0.7)),
                 ("split_c", split_reversed(1, [1, 2])),
                 ("split_h", split_one(2, [2, 3], 1)),
                 ("split_w", split_one(3, [4, 2], 0)),
                 ("slice_w", slice_([-4], [5], [3])),
                 ("slice_c", slice_([1], [3], [1])),
                 ("transpose_hw", transpose([0, 1, 3, 2])),
                 ("transpose_nhwc", transpose([0, 2, 3, 1])),
                 ("transpose_chw", transpose([0, 3, 1, 2]))]
        for name, build in cases:
            for qop in (False, True):
                if name in ("pad_value", "split_c") and qop:
                    continue    # a float pad value; a plain Concat of int8 tensors (QOperator has QLinearConcat)
                tag = f"lay_{name}_{int(qop)}"
                path = self.layout_graph(tag, shape, build, qop)
                layers, want, got = self.run_layout(path, tag)
                np.testing.assert_array_equal(got, want, tag)
        # A slice and a transpose in float, as ONNX Runtime leaves them in
        # QOperator form, quantized once onto another grid: both move values
        # on the input's grid, and a requantizing table follows.
        def chain(nodes, inits, x):
            slice_([1], [4], [2])(nodes, inits, x)
            nodes.append(helper.make_node("Transpose", ["sl"], ["t"], perm=[0, 3, 1, 2]))
            return "t"
        tag = "lay_chain"
        path = self.layout_graph(tag, shape, chain, False, out_grid=(0.031, 40))
        layers, want, got = self.run_layout(path, tag)
        self.assertEqual([l.op_type for l in layers], ["Slice", "Transpose", "Lookup"])
        np.testing.assert_array_equal(got, want, tag)
        # A grid change (ONNX Runtime ran the op in float): a requantizing
        # table follows the move.
        tag = "lay_slice_requantized"
        path = self.layout_graph(tag, shape, slice_([1], [4], [2]), False, out_grid=(0.031, 40))
        layers, want, got = self.run_layout(path, tag)
        self.assertEqual([l.op_type for l in layers], ["Slice", "Lookup"])
        np.testing.assert_array_equal(got, want, tag)

    def test_nearest_resize_matches_onnx_runtime(self):
        """ONNX Runtime's index for every coordinate transformation and
        rounding mode, upsampling and downsampling by whole and fractional
        ratios, from sizes and from scales: the model equals ONNX Runtime."""
        from onnx import helper, numpy_helper
        transforms = ("half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric", "tf_half_pixel_for_nn")
        modes = ("round_prefer_floor", "round_prefer_ceil", "floor", "ceil")
        k = 0
        for in_hw, out_hw in (((5, 6), (13, 9)), ((7, 9), (3, 4)), ((4, 4), (8, 12)), ((6, 5), (1, 7))):
            for transform in transforms:
                for mode in modes:
                    k += 1
                    use_scales = in_hw == (4, 4)

                    def build(nodes, inits, x, out_hw=out_hw, in_hw=in_hw, transform=transform, mode=mode,
                              use_scales=use_scales):
                        if use_scales:
                            inits.append(numpy_helper.from_array(
                                np.array([1, 1, out_hw[0] / in_hw[0], out_hw[1] / in_hw[1]], np.float32), "sc"))
                            ins = [x, "", "sc"]
                        else:
                            inits.append(numpy_helper.from_array(np.array([1, 2] + list(out_hw), np.int64), "sz"))
                            ins = [x, "", "", "sz"]
                        nodes.append(helper.make_node("Resize", ins, ["r"], mode="nearest",
                                                      coordinate_transformation_mode=transform, nearest_mode=mode))
                        return "r"
                    tag = f"nearest_{k}"
                    path = self.layout_graph(tag, [1, 2] + list(in_hw), build, qop=k % 2 == 0)
                    layers, want, got = self.run_layout(path, tag, n_samples=2)
                    self.assertEqual(layers[0].op_type, "ResizeNearest")
                    np.testing.assert_array_equal(got, want, f"{in_hw}->{out_hw} {transform} {mode}")

    def test_bilinear_resize_tracks_onnx_runtime(self):
        """A linear Resize runs TFLite's integer bilinear kernel; ONNX
        Runtime interpolates in float and rounds once, so the model is
        within one step of it, and mostly equal, for half_pixel,
        align_corners and asymmetric. In QOperator form, where ONNX Runtime
        truncates the int8 interpolation toward zero, it is refused."""
        from onnx import helper, numpy_helper
        for transform, in_hw, out_hw in (("half_pixel", (5, 6), (10, 12)), ("align_corners", (5, 6), (13, 9)),
                                         ("asymmetric", (4, 6), (8, 18)), ("pytorch_half_pixel", (6, 4), (12, 8))):
            def build(nodes, inits, x, out_hw=out_hw, transform=transform):
                inits.append(numpy_helper.from_array(np.array([1, 2] + list(out_hw), np.int64), "sz"))
                nodes.append(helper.make_node("Resize", [x, "", "", "sz"], ["r"], mode="linear",
                                              coordinate_transformation_mode=transform))
                return "r"
            tag = f"bilinear_{transform}"
            path = self.layout_graph(tag, [1, 2] + list(in_hw), build, qop=False)
            layers, want, got = self.run_layout(path, tag, n_samples=8)
            diff = np.abs(want - got)
            print(f"\n  bilinear {transform}: max |ort - tinymind| = {diff.max()} LSB, "
                  f"{100 * np.mean(diff == 0):.1f}% exact")
            self.assertLessEqual(int(diff.max()), 1, transform)
            self.assertGreater(float(np.mean(diff == 0)), 0.6, transform)
            path = self.layout_graph(f"{tag}_qop", [1, 2] + list(in_hw), build, qop=True)
            with self.assertRaisesRegex(ValueError, "QOperator", msg=transform):
                ti.parse_onnx_model(path)

    def test_reduce_max_and_argmax_are_exact(self):
        """ReduceMax over C, over H and W, over W and over C without keepdims,
        onto the input's grid and onto another (a requantizing table
        follows), and ArgMax over C, H and W, in QDQ and QOperator form:
        comparisons only, so the model equals ONNX Runtime."""
        from onnx import helper

        def reduce_max(axes, keepdims):
            def build(nodes, inits, x):
                nodes.append(helper.make_node("ReduceMax", [x], ["r"], axes=axes, keepdims=keepdims))
                return "r"
            return build

        def argmax(axis, keepdims):
            def build(nodes, inits, x):
                nodes.append(helper.make_node("ArgMax", [x], ["a"], axis=axis, keepdims=keepdims))
                return "a"
            return build
        shape = [1, 4, 5, 6]
        k = 0
        for axes, keepdims in (([1], 1), ([2, 3], 1), ([3], 1), ([1], 0), ([2, 3], 0)):
            for qop, grid in ((False, None), (False, (0.031, 40)), (True, None)):
                k += 1
                tag = f"reduce_max_{k}"
                # ReduceMax is in float in both of ONNX Runtime's forms; the
                # QOperator case reduces the int8 tensor directly.
                path = self.layout_graph(tag, shape, reduce_max(axes, keepdims), qop, out_grid=grid)
                path = self.opset13(path)
                layers, want, got = self.run_layout(path, tag)
                self.assertEqual(layers[0].op_type, "ReduceMax")
                self.assertEqual(len(layers), 2 if grid else 1)
                np.testing.assert_array_equal(got, want, f"{axes} keepdims={keepdims} grid={grid} qop={qop}")
        for axis, keepdims in ((1, 0), (1, 1), (2, 1), (3, 1)):
            for qop in (False, True):
                tag = f"argmax_{axis}_{keepdims}_{int(qop)}"
                path = self.layout_graph(tag, shape, argmax(axis, keepdims), qop, quantize_output=False)
                layers, want, got = self.run_layout(path, tag)
                self.assertEqual([l.op_type for l in layers], ["ArgMax"])
                self.assertGreater(len(np.unique(want)), 2)
                np.testing.assert_array_equal(got, want, tag)

    def opset13(self, path):
        """The model at opset 13, where ReduceMax takes its axes as an
        attribute (at 18 they are an input)."""
        model = onnx.load(path)
        model.opset_import[0].version = 13
        onnx.save(model, path)
        return path

    def test_activation_matmul_tracks_onnx_runtime(self):
        """A MatMul of two activations on different grids, as QDQ and as
        QLinearMatMul: a map with channels times its own transpose (both
        moved to NCHW and the result back), and times a one-channel slice
        broadcast over the channels. TFLite's integer kernel is within one
        step of ONNX Runtime's."""
        from onnx import helper, numpy_helper

        def build(broadcast, qop):
            def body(nodes, inits, x):
                inits.extend([numpy_helper.from_array(np.array(v, dt), n) for n, v, dt in (
                    ("sb", 0.071, np.float32), ("zb", 9, np.int8), ("sy", 0.43, np.float32), ("zy", -7, np.int8),
                    ("st", [0], np.int64), ("en", [1], np.int64), ("ax", [1], np.int64))])
                # B: the input moved in float (a Slice, or a Transpose) and
                # quantized onto another grid.
                if qop:
                    nodes.append(helper.make_node("DequantizeLinear", [x, "s_in", "z_in"], ["xf_b"]))
                    src = "xf_b"
                else:
                    src = x
                if broadcast:
                    nodes.append(helper.make_node("Slice", [src, "st", "en", "ax"], ["sl"]))
                    src = "sl"
                else:
                    nodes.append(helper.make_node("Transpose", [src], ["tr"], perm=[0, 1, 3, 2]))
                    src = "tr"
                nodes.append(helper.make_node("QuantizeLinear", [src, "sb", "zb"], ["bq"]))
                if qop:
                    nodes.append(helper.make_node("QLinearMatMul", [x, "s_in", "z_in", "bq", "sb", "zb", "sy",
                                                                    "zy"], ["mq"]))
                    nodes.append(helper.make_node("DequantizeLinear", ["mq", "sy", "zy"], ["m_out"]))
                    nodes.append(helper.make_node("QuantizeLinear", ["m_out", "s_out", "z_out"], ["m_q2"]))
                    return "m_q2"
                nodes.append(helper.make_node("DequantizeLinear", ["bq", "sb", "zb"], ["bf"]))
                nodes.append(helper.make_node("MatMul", [x, "bf"], ["m"]))
                return "m"
            return body
        for broadcast in (False, True):
            for qop in (False, True):
                tag = f"act_matmul_{int(broadcast)}_{int(qop)}"
                shape = [1, 3, 5, 5]
                if qop:
                    path = self.qop_matmul_graph(tag, shape, build(broadcast, True))
                else:
                    path = self.layout_graph(tag, shape, build(broadcast, False), False, out_grid=(0.43, -7))
                layers, want, got = self.run_layout(path, tag, n_samples=8)
                mm = [l for l in layers if l.op_type == "BatchMatMul"]
                self.assertEqual(len(mm), 1, [l.op_type for l in layers])
                self.assertEqual(mm[0].geometry["RhsBroadcast"], broadcast)
                diff = np.abs(want - got)
                print(f"\n  {tag}: max |ort - tinymind| = {diff.max()} LSB, {100 * np.mean(diff == 0):.1f}% exact")
                self.assertLessEqual(int(diff.max()), 1, tag)
                self.assertGreater(float(np.mean(diff == 0)), 0.8, tag)
                self.assertGreater(len(np.unique(want)), 50, tag)

    def qop_matmul_graph(self, tag, in_shape, body):
        """A QOperator model: the int8 input, the QLinearMatMul body builds,
        and its result dequantized."""
        from onnx import TensorProto, helper, numpy_helper
        inits = [numpy_helper.from_array(np.array(0.05, np.float32), "s_in"),
                 numpy_helper.from_array(np.array(-3, np.int8), "z_in"),
                 numpy_helper.from_array(np.array(0.43, np.float32), "s_out"),
                 numpy_helper.from_array(np.array(-7, np.int8), "z_out")]
        nodes = [helper.make_node("QuantizeLinear", ["input", "s_in", "z_in"], ["xq"])]
        y = body(nodes, inits, "xq")
        nodes.append(helper.make_node("DequantizeLinear", [y, "s_out", "z_out"], ["out"]))
        graph = helper.make_graph(nodes, tag, [helper.make_tensor_value_info("input", TensorProto.FLOAT, in_shape)],
                                  [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)], inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 9
        path = os.path.join(self.workdir, f"{tag}.onnx")
        onnx.save(model, path)
        return path

    def test_reduce_and_argmax_refusals(self):
        """A ReduceMax over C and H (not adjacent in NHWC), a ReduceMax over
        W without keepdims (its result would be held as [H, C], ONNX's is
        [C, H]), an ArgMax with select_last_index, and an ArgMax whose
        indices a later op reads are refused."""
        from onnx import helper

        def node(op, out, **kw):
            def build(nodes, inits, x):
                nodes.append(helper.make_node(op, [x], [out], **kw))
                return out
            return build

        def argmax_then_cast(nodes, inits, x):
            nodes.append(helper.make_node("ArgMax", [x], ["a"], axis=1))
            nodes.append(helper.make_node("Cast", ["a"], ["c"], to=1))
            return "c"
        cases = (("reduce_ch", node("ReduceMax", "r", axes=[1, 2], keepdims=1), True, "not adjacent"),
                 ("reduce_w_flat", node("ReduceMax", "r", axes=[3], keepdims=0), True, "another order"),
                 ("argmax_last", node("ArgMax", "a", axis=1, select_last_index=1), False, "select_last_index"),
                 ("argmax_read", argmax_then_cast, None, "model's output"))
        for name, build, quantized, pattern in cases:
            path = self.layout_graph(f"refuse_{name}", [1, 3, 5, 6], build, False,
                                     quantize_output=bool(quantized))
            if quantized:
                path = self.opset13(path)
            with self.assertRaisesRegex(ValueError, pattern, msg=name):
                ti.parse_onnx_model(path)

    def test_layout_refusals(self):
        """A reflect pad, a strided slice, a slice along two axes and a
        slice of a flattened map (held in H, W, C order) are refused."""
        from onnx import helper, numpy_helper

        def const(inits, name, values):
            inits.append(numpy_helper.from_array(np.array(values, np.int64), name))
            return name

        def reflect(nodes, inits, x):
            nodes.append(helper.make_node("Pad", [x, const(inits, "pads", [0, 0, 1, 1, 0, 0, 1, 1])], ["p"],
                                          mode="reflect"))
            return "p"

        def strided(nodes, inits, x):
            nodes.append(helper.make_node("Slice", [x, const(inits, "st", [0]), const(inits, "en", [5]),
                                                    const(inits, "ax", [2]), const(inits, "sp", [2])], ["s"]))
            return "s"

        def two_axes(nodes, inits, x):
            nodes.append(helper.make_node("Slice", [x, const(inits, "st", [1, 1]), const(inits, "en", [3, 4]),
                                                    const(inits, "ax", [2, 3])], ["s"]))
            return "s"

        def flat(nodes, inits, x):
            nodes.append(helper.make_node("Flatten", [x], ["f"], axis=1))
            nodes.append(helper.make_node("Slice", ["f", const(inits, "st", [2]), const(inits, "en", [9]),
                                                    const(inits, "ax", [1])], ["s"]))
            return "s"
        for name, build, pattern in (("reflect", reflect, "mode=reflect"), ("strided", strided, "steps"),
                                     ("two_axes", two_axes, "along 2 axes"), ("flat", flat, "flattened")):
            # The flattened map is sliced as an int8 tensor (QOperator form).
            with self.assertRaisesRegex(ValueError, pattern, msg=name):
                ti.parse_onnx_model(self.layout_graph(f"refuse_{name}", [1, 3, 5, 6], build, qop=name == "flat"))

    def test_float_op_refusals(self):
        """A chain of ops ONNX Runtime computes in float with no
        QuantizeLinear between them, a Max of three inputs and a PRelu whose
        slope is an activation are refused."""
        from onnx import helper

        def chain(nodes, inits, q, x):
            nodes.append(helper.make_node("LeakyRelu", [x], ["leaky"], alpha=0.3))
            leaky = q("leaky", 0.023, 40)
            nodes.append(helper.make_node("Sub", [x, leaky], ["sub"]))
            nodes.append(helper.make_node("Max", ["sub", leaky], ["max"]))
            return q("max", 0.02, 0)

        def three(nodes, inits, q, x):
            nodes.append(helper.make_node("LeakyRelu", [x], ["leaky"], alpha=0.3))
            leaky = q("leaky", 0.023, 40)
            nodes.append(helper.make_node("Max", [x, leaky, x], ["max"]))
            return q("max", 0.02, 0)

        def slope(nodes, inits, q, x):
            nodes.append(helper.make_node("LeakyRelu", [x], ["leaky"], alpha=0.3))
            leaky = q("leaky", 0.023, 40)
            nodes.append(helper.make_node("PRelu", [x, leaky], ["prelu"]))
            return q("prelu", 0.02, 0)
        for tag, fn, pattern in (("chain", chain, "not quantized"), ("three", three, "of 3 inputs"),
                                 ("slope", slope, "not a constant")):
            with self.assertRaisesRegex(ValueError, pattern, msg=tag):
                ti.parse_onnx_model(self.qdq_graph(f"refuse_{tag}", fn, None))

    def test_requantization_between_layers_is_refused(self):
        """A Q -> DQ pair at another scale between two layers changes the
        tensor's grid, which no record carries."""
        from onnx import helper, numpy_helper
        path = export_and_quantize(ResNetish(False), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", False, "requant")
        model = onnx.load(path)
        g = model.graph
        gemm = next(n for n in g.node if n.op_type == "Gemm")
        dq = next(n for n in g.node if n.output[0] == gemm.input[0])
        scale = numpy_helper.to_array(next(i for i in g.initializer if i.name == dq.input[1]))
        g.initializer.append(numpy_helper.from_array(np.array(scale * 1.5, dtype=np.float32), "rq_scale"))
        nodes = list(g.node)
        at = nodes.index(gemm)
        nodes[at:at] = [helper.make_node("QuantizeLinear", [dq.output[0], "rq_scale", dq.input[2]], ["rq_q"]),
                        helper.make_node("DequantizeLinear", ["rq_q", "rq_scale", dq.input[2]], ["rq_dq"])]
        gemm.input[0] = "rq_dq"
        del g.node[:]
        g.node.extend(nodes)
        edited = os.path.join(self.workdir, "requant_edited.onnx")
        onnx.save(model, edited)
        with self.assertRaisesRegex(ValueError, "another grid"):
            ti.parse_onnx_model(edited)

    def test_softmax_over_another_axis_is_refused(self):
        class ColSoftmax(nn.Module):
            def __init__(self):
                super().__init__()
                self.f = nn.Linear(5, 3)

            def forward(self, x):
                return torch.softmax(self.f(x), dim=0)
        for fmt in ("QDQ", "QOperator"):
            path = export_and_quantize(ColSoftmax(), (1, 5), self.workdir, fmt, False, "colsoftmax")
            with self.assertRaisesRegex(ValueError, "axis", msg=fmt):
                ti.parse_onnx_model(path)


class Emitter(unittest.TestCase):
    """Runs without onnx: the header layout for a hand-built layer."""

    def test_header_fields(self):
        w = np.arange(-6, 6, dtype=np.int8).reshape(2, 6)
        layer = ti._finish_weight_layer("Dense", "fc", "x", 0.05, 3, "y", 0.1, -5, w,
                                        [0.02], np.array([0.5, -0.25]),
                                        {"NumInputs": 6, "NumOutputs": 2})
        self.assertEqual(layer.bias.tolist(), [lround_ref(0.5 / 0.001), lround_ref(-0.25 / 0.001)])
        m, s = ti.quantize_multiplier(0.05 * 0.02 / 0.1)
        self.assertEqual((layer.multipliers[0], layer.shifts[0]), (m, s))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.hpp")
            ti.emit_weights_header(path, "net", [layer])
            text = open(path).read()
        for needle in ("kfc_Weights[12]", "kfc_Biases[2]", "kfc_Multiplier", "kfc_Shift",
                       "kfc_NumInputs = 6", "kfc_InputZeroPoint  = 3", "kfc_OutputZeroPoint = -5",
                       "kfc_HasBias = true", "kfc_PerChannel = false"):
            self.assertIn(needle, text)

    @staticmethod
    def dense(weight, bias, scales=(1.0,), input_zp=-128):
        weight = np.asarray(weight, dtype=np.int8)
        return ti._finish_weight_layer("Dense", "fc", "x", 1.0, input_zp, "y", 1.0, 0, weight, list(scales),
                                       bias, {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]})

    def test_bias_that_does_not_fit_int32_is_refused(self):
        low, high = -(1 << 31), (1 << 31) - 1
        self.assertEqual(self.dense([[0], [0]], [low, high]).bias.tolist(), [low, high])
        for bias in ([0.0, 1.0], [0.0, -1.0]):
            with self.assertRaisesRegex(ValueError, "fc: the bias of output channel 1 .* does not fit int32"):
                self.dense([[127], [0]], bias, scales=[1e-10])
        # Per channel, each bias has its own scale.
        self.dense([[127], [127]], [1.0, 1.0], scales=[1.0, 1e-9])
        with self.assertRaisesRegex(ValueError, "output channel 1"):
            self.dense([[127], [127]], [1.0, 1.0], scales=[1.0, 1e-10])

    def test_bias_stored_at_the_limit_survives_a_float32_scale(self):
        # A QDQ model holds the bias scale as float32(input * weight scale).
        rng = np.random.default_rng(7)
        past = 0
        for scale in rng.uniform(1e-6, 1e-3, 200):
            real = 0x7FFFFFFF * float(np.float32(scale))
            past += ti.lround(real / scale) > 0x7FFFFFFF
            self.assertGreater(ti.bias_to_int32(real, scale, "fc", 0), 0x7FFFFFFF - 512)
        self.assertGreater(past, 0)

    def test_int4_bias_and_sum_are_bounded(self):
        # Codes of 1 become codes of 7 on a 7 times finer scale, and the bias
        # grows with them.
        most = 0x7FFFFFFF
        fits = (most - 7 * 255) // 7
        q4 = cg.requantize_int4(self.dense([[1]], [float(fits)]))
        self.assertEqual((q4.codes.tolist(), q4.biases.tolist()), ([[7]], [7 * fits]))
        with self.assertRaisesRegex(ValueError, r"fc \(int4\): the sum of output channel 0"):
            cg.requantize_int4(self.dense([[1]], [float(fits + 1)]))
        with self.assertRaisesRegex(ValueError, r"fc \(int4\): the bias of output channel 0"):
            cg.requantize_int4(self.dense([[1]], [float(most // 7 + 100)]))

    def test_weights_only_import_checks_the_sums(self):
        limit = 0x7FFFFFFF // (127 * 255)
        for n, refused in ((limit, False), (limit + 1, True)):
            layer = self.dense(np.full((1, n), 127), None)
            with self.subTest(n=n), tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(ti, "parse_onnx_model", return_value=[layer]):
                path = os.path.join(d, "w.hpp")
                if refused:
                    with self.assertRaisesRegex(ValueError, "past the int32 accumulator"):
                        ti.import_onnx_model("model.onnx", path, "net")
                else:
                    ti.import_onnx_model("model.onnx", path, "net")
                self.assertEqual(os.path.exists(path), not refused)

    def test_add_and_maxpool_fields(self):
        add = ti.OnnxQuantizedLayer(op_type="Add", name="res", input_name="a", input_scale=0.05,
                                    input_zp=3, output_name="y", output_scale=0.1, output_zp=-5,
                                    input_b_name="b", input_b_scale=0.02, input_b_zp=-7, sources=[0, -1])
        pool = ti.OnnxQuantizedLayer(op_type="MaxPool", name="mp", input_name="y", input_scale=0.1,
                                     input_zp=-5, output_name="z", output_scale=0.1, output_zp=-5,
                                     geometry={"InputHeight": 4, "KernelHeight": 2}, sources=[1])
        stand_in = ti.OnnxQuantizedLayer(op_type="Relu", name="first", input_name="x", input_scale=0.05,
                                         input_zp=3, output_name="a", output_scale=0.05, output_zp=3,
                                         sources=[-1])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.hpp")
            ti.emit_weights_header(path, "net", [stand_in, add, pool])
            text = open(path).read()
        for needle in ("kres_InputBScale     = 0.02f", "kres_InputBZeroPoint = -7",
                       "// Add res (reads first, the model's input)", "kmp_InputHeight = 4",
                       "kmp_KernelHeight = 2", "kb_ZeroPoint = -7"):
            self.assertIn(needle, text)


# ---------------------------------------------------------------------------
# Whole-model code generation (tinymind_model_codegen).
# ---------------------------------------------------------------------------

class AveragePoolAccumulator(unittest.TestCase):
    """Runs without onnx: an average pool whose sum can pass 32 bits gets an
    int64_t accumulator, which cpp/qpool2d.hpp requires."""

    @staticmethod
    def geometry(h, w, kh=None, kw=None):
        return {"InputHeight": h, "InputWidth": w, "InputChannels": 1,
                "KernelHeight": kh or h, "KernelWidth": kw or w, "StrideH": 1, "StrideW": 1,
                "OutputHeight": h - min(kh or h, h) + 1, "OutputWidth": w - min(kw or w, w) + 1}

    def test_limits(self):
        for bits, h, w, want in ((16, 256, 256, "int32_t"), (16, 1, 65537, "int64_t"),
                                 (8, 4096, 4096, "int32_t"), (8, 4097, 4096, "int64_t")):
            self.assertEqual(cg._pool_accum(self.geometry(h, w), bits), want, (bits, h, w))
        # Only the window counts, and only its part inside the input.
        self.assertEqual(cg._pool_accum(self.geometry(512, 512, 3, 3), 16), "int32_t")
        self.assertEqual(cg._pool_accum(self.geometry(256, 256, 300, 300), 16), "int32_t")

    @unittest.skipUnless(GXX, "needs g++")
    def test_generated_pools_compile(self):
        # One row or column too many for an int32_t in each storage type, as
        # a global pool and as a windowed one.
        for bits, h, w, blob in ((16, 257, 256, False), (8, 4097, 4096, False), (8, 4097, 4096, True)):
            for rows in (h, h + 1):
                g = self.geometry(rows, w, h, w)
                pool = ti.OnnxQuantizedLayer(op_type="AvgPool2D", name="pool", input_name="x", input_scale=0.1,
                                             input_zp=0, output_name="y", output_scale=0.1, output_zp=0,
                                             geometry=g, sources=[-1])
                pool.activation_bits = bits
                pool.act_min, pool.act_max = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                with self.subTest(bits=bits, rows=rows, blob=blob), tempfile.TemporaryDirectory() as d:
                    weights, model = os.path.join(d, "w.hpp"), os.path.join(d, "m.hpp")
                    ti.emit_weights_header(weights, "net", [pool])
                    cg.emit_model_header(model, "net", [pool], "w.hpp", activation_bits=bits, weights_blob=blob)
                    with open(model) as f:
                        self.assertIn(f"AvgPool2D<int{bits}_t, int64_t, ", f.read())
                    src = os.path.join(d, "m.cpp")
                    with open(src, "w") as f:
                        f.write('#include "m.hpp"\nint main() { return 0; }\n')
                    subprocess.run([GXX, "-std=c++14", "-fsyntax-only", "-DTINYMIND_ENABLE_QUANTIZATION=1",
                                    "-I", os.path.join(REPO, "cpp"), "-I", os.path.join(REPO, "cpp", "include"),
                                    src], check=True)


class AveragePoolWeight(unittest.TestCase):
    """The tap weight of a depthwise average pool keeps the window sum inside
    int32 for any input."""

    def test_limits(self):
        for area, want in ((1, 64), (131586, 64), (131587, 32), (263172, 32), (263173, 16), (8421504, 1)):
            self.assertEqual(ti.avg_pool_weight(area), want, area)
            self.assertLess(area * 255 * want, 1 << 31)
        with self.assertRaisesRegex(ValueError, "can overflow int32"):
            ti.avg_pool_weight(8421505)

    @unittest.skipUnless(HAVE_STACK and GXX, "needs torch, onnx, onnxruntime and g++")
    def test_large_global_pool(self):
        """A 364 x 364 global average pool (132,496 taps) of a map at the top
        of its range, against ONNX Runtime. With a weight of 64 its sum is
        past int32."""
        n = 364
        h, tp = onnx.helper, onnx.TensorProto
        nodes = [h.make_node("DequantizeLinear", ["xq", "sx", "zx"], ["x"]),
                 h.make_node("GlobalAveragePool", ["x"], ["y"], name="pool"),
                 h.make_node("QuantizeLinear", ["y", "sy", "zy"], ["yq"])]
        graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("xq", tp.INT8, [1, 2, n, n])],
                             [h.make_tensor_value_info("yq", tp.INT8, [1, 2, 1, 1])],
                             [h.make_tensor("sx", tp.FLOAT, [], [0.02]), h.make_tensor("zx", tp.INT8, [], [-128]),
                              h.make_tensor("sy", tp.FLOAT, [], [0.025]), h.make_tensor("zy", tp.INT8, [], [-100])])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pool.onnx")
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8), path)
            layers = ti.parse_onnx_model(path)
            self.assertEqual([l.op_type for l in layers], ["AveragePool"])
            self.assertEqual(set(np.unique(layers[0].weight)), {32})
            q = np.full((1, 2, n, n), 127, dtype=np.int8)
            q[0, 1, ::3] = 50
            want = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"xq": q})[0]
            exe, _ = compile_model(layers, d, "bigpool", extra=["-fsanitize=undefined", "-fno-sanitize-recover=all"])
            got, = run_exes([exe], [q.transpose(0, 2, 3, 1)])
            self.assertEqual(np.asarray(got).reshape(-1).tolist(), want.reshape(-1).tolist())


@unittest.skipUnless(GXX, "needs g++")
class ResidualDeltas(unittest.TestCase):
    """Runs without onnx: where backward() adds the deltas of two branches,
    a fixed-point sum stops at the end of its format. Wrapped, it has the
    wrong sign, and the step moves the bias away from the target."""

    @staticmethod
    def dense(name, source):
        mult, shift = ti.quantize_multiplier(0.01)
        return ti.OnnxQuantizedLayer(
            op_type="Dense", name=name, input_name="x", input_scale=0.1, input_zp=0, output_name=name,
            output_scale=0.1, output_zp=0, weight=np.array([[100]], dtype=np.int8), weight_scale=0.01,
            weight_scales=[0.01], bias=np.array([0], dtype=np.int32), bias_scale=0.001, multipliers=[mult],
            shifts=[shift], geometry={"NumInputs": 1, "NumOutputs": 1}, sources=[source])

    def test_sum_of_branches_stops_at_the_format(self):
        # first -> relu -> add(relu, first) -> last: first takes two deltas.
        relu = ti.OnnxQuantizedLayer(op_type="Relu", name="relu", input_name="a", input_scale=0.1, input_zp=0,
                                     output_name="r", output_scale=0.1, output_zp=0, sources=[0])
        add = ti.OnnxQuantizedLayer(op_type="Add", name="res", input_name="r", input_scale=0.1, input_zp=0,
                                    output_name="s", output_scale=0.1, output_zp=0, input_b_name="a",
                                    input_b_scale=0.1, input_b_zp=0, sources=[1, 0])
        layers = [self.dense("first", -1), relu, add, self.dense("last", 2)]
        with tempfile.TemporaryDirectory() as d:
            ti.emit_weights_header(os.path.join(d, "w.hpp"), "net", layers)
            cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers, "w.hpp", trainable={"first": "bias"},
                                 train_value_type="q16.16")
            exe = _compile('''#include "m.hpp"
#include <cstdio>
int main()
{
    static int8_t arena[net::kModelArenaSize];
    static net::ModelTrainValue deltas[net::kModelDeltaSize];
    const int32_t raws[2] = {-1310720000, 1310720000};   // 20000 in Q16.16
    for (const int32_t raw : raws)
    {
        net::ModelTrainable params;
        net::initTrainable(params);
        const int8_t input[1] = {10};
        int8_t output[1];
        net::forward(params, input, output, arena);
        deltas[0] = net::ModelTrainValue(static_cast<net::ModelTrainValue::FullWidthFieldType>(raw));
        net::backward(params, input, output, arena, deltas, net::ModelTrainValue(static_cast<net::ModelTrainValue::FullWidthFieldType>(64)));
        std::printf("%d %d\\n", static_cast<int>(output[0]), static_cast<int>(params.first_biases[0]));
    }
    return 0;
}
''', d, "residual", ["-DTINYMIND_ENABLE_QUANTIZATION=1"])
            out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split("\n")
        # 2 x 20000 stops at 32768; times the rate 1/1024, over the bias scale 0.001.
        for line, want in zip(out, (-32000, 32000)):
            value, bias = (int(v) for v in line.split())
            self.assertEqual(value, 20)
            self.assertLess(abs(bias - want), 200)


def simulate_plan(layers, sizes, plan, overlap=None):
    """Run the plan on a byte-tagged arena, independently of the planner's
    own bookkeeping: each layer checks that every arena input still holds the
    bytes its producer wrote, then stamps its output. An element-wise layer may
    write over the input it reads, and a layer in overlap over its one input
    when its output starts at least that many bytes below it. Returns the
    first violation, or None."""
    last = len(layers) - 1
    arena = [None] * max(plan.arena_size, 1)
    for i, layer in enumerate(layers):
        for j in layer.sources:
            if j < 0:
                continue
            o = plan.offsets[j]
            if any(arena[o + k] != j for k in range(sizes[j])):
                return f"layer {i} reads layer {j}'s output after it was overwritten"
        if i == last:
            break
        o = plan.offsets[i]
        for j in layer.sources:
            if j < 0 or layer.op_type in cg.IN_PLACE_OPS and plan.offsets[j] == o:
                continue
            if overlap and i in overlap and plan.offsets[j] - o >= overlap[i]:
                continue
            if o < plan.offsets[j] + sizes[j] and plan.offsets[j] < o + sizes[i]:
                return f"layer {i} writes over its input {j}"
        for k in range(sizes[i]):
            arena[o + k] = i
    return None


def _rec(op, sources, name=None):
    return ti.OnnxQuantizedLayer(op_type=op, name=name or f"{op}{len(sources)}", input_name="x",
                                 input_scale=0.1, input_zp=0, output_scale=0.1, output_zp=0,
                                 sources=list(sources))


class Planner(unittest.TestCase):
    """Runs without onnx: the memory planner on hand-built graphs."""

    def plan(self, layers, sizes, **kw):
        plan = cg.plan_memory(layers, sizes, **kw)
        cg.check_plan(plan, layers, kw.get("overlap"))
        self.assertIsNone(simulate_plan(layers, sizes, plan, kw.get("overlap")))
        self.assertLessEqual(plan.lower_bound, plan.arena_size)
        self.assertLessEqual(plan.arena_size, plan.unshared_size)
        return plan

    def test_chain_reuses_two_buffers(self):
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Conv", [1]), _rec("Conv", [2]), _rec("Dense", [3])]
        sizes = {0: 100, 1: 52, 2: 100, 3: 12, 4: 4}
        plan = self.plan(layers, sizes)
        self.assertEqual(plan.arena_size, 152)
        self.assertEqual(plan.unshared_size, 264)

    def test_element_wise_layer_overwrites_its_dying_input(self):
        layers = [_rec("Conv", [-1]), _rec("Sigmoid", [0]), _rec("Dense", [1])]
        plan = self.plan(layers, {0: 40, 1: 40, 2: 4})
        self.assertEqual(plan.offsets[0], plan.offsets[1])
        self.assertEqual(plan.arena_size, 40)
        off = self.plan(layers, {0: 40, 1: 40, 2: 4}, in_place=False)
        self.assertEqual(off.arena_size, 80)

    def test_element_wise_layer_keeps_an_input_read_later(self):
        # conv -> relu -> add(relu, conv): the conv output is still needed.
        layers = [_rec("Conv", [-1]), _rec("Relu", [0]), _rec("Add", [1, 0]), _rec("Dense", [2])]
        plan = self.plan(layers, {0: 40, 1: 40, 2: 40, 3: 4})
        self.assertNotEqual(plan.offsets[0], plan.offsets[1])
        # The add may overwrite either input, both die there.
        self.assertIn(plan.offsets[2], (plan.offsets[0], plan.offsets[1]))

    def test_alignment(self):
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Conv", [1]), _rec("Dense", [2])]
        plan = self.plan(layers, {0: 5, 1: 7, 2: 3, 3: 1}, alignment=8)
        self.assertTrue(all(o % 8 == 0 for o in plan.offsets.values()))
        self.assertEqual(plan.arena_size, 16)

    def test_random_graphs(self):
        rng = np.random.default_rng(3)
        for trial in range(400):
            n = int(rng.integers(2, 14))
            layers, sizes = [], {}
            for i in range(n):
                op = str(rng.choice(["Conv", "Relu", "Sigmoid", "Add", "MaxPool"]))
                if op == "Add" and i >= 1:
                    srcs = [int(rng.integers(-1, i)), int(rng.integers(-1, i))]
                    sizes[i] = sizes.get(srcs[0], 0) or int(rng.integers(1, 200))
                    # an Add needs equal input sizes; make the second match the first
                    if srcs[1] >= 0 and sizes.get(srcs[1]) != sizes[i]:
                        srcs[1] = srcs[0]
                    if srcs[0] < 0:
                        sizes[i] = sizes.setdefault(-1, int(rng.integers(1, 200)))
                        if srcs[1] >= 0 and sizes[srcs[1]] != sizes[i]:
                            srcs[1] = -1
                elif op in ("Relu", "Sigmoid") and i >= 1:
                    srcs = [int(rng.integers(-1, i))]
                    sizes[i] = sizes.setdefault(srcs[0], int(rng.integers(1, 200)))
                else:
                    op = "Conv"
                    srcs = [int(rng.integers(-1, i)) if i else -1]
                    sizes[i] = int(rng.integers(1, 200))
                layers.append(_rec(op, srcs, name=f"l{i}"))
            for in_place in (True, False):
                with self.subTest(trial=trial, in_place=in_place):
                    self.plan(layers, sizes, in_place=in_place)

    def test_overlap_shares_bytes_with_a_dying_input(self):
        # conv0 -> conv1 (output at least 20 bytes below its input) -> dense:
        # 120 bytes instead of 200.
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Dense", [1])]
        sizes = {0: 100, 1: 100, 2: 4}
        self.assertEqual(self.plan(layers, sizes).arena_size, 200)
        plan = self.plan(layers, sizes, overlap={1: 20})
        self.assertEqual(plan.arena_size, 120)
        self.assertEqual(plan.lower_bound, 120)
        self.assertEqual(plan.offsets[0] - plan.offsets[1], 20)
        # Displacements are aligned up: 21 bytes take 24.
        self.assertEqual(self.plan(layers, sizes, overlap={1: 21}).arena_size, 124)
        # A displacement as large as the output shares nothing.
        self.assertEqual(self.plan(layers, sizes, overlap={1: 100}).arena_size, 200)

    def test_overlap_chain_drifts_down(self):
        # A second overlapped layer (conv2, 8 bytes below conv1) must go
        # below conv1, which already sits 20 below conv0: 128 bytes, though
        # no single layer needs more than 120.
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Conv", [1]), _rec("Dense", [2])]
        sizes = {0: 100, 1: 100, 2: 40, 3: 4}
        plan = self.plan(layers, sizes, overlap={1: 20, 2: 8})
        self.assertEqual(plan.arena_size, 128)
        self.assertEqual(plan.lower_bound, 120)

    def test_overlap_needs_its_input_to_die(self):
        # conv0 feeds the add after conv1, so conv1 may not write over it.
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Add", [1, 0]), _rec("Dense", [2])]
        sizes = {0: 64, 1: 64, 2: 64, 3: 4}
        plan = self.plan(layers, sizes, overlap={1: 8})
        self.assertEqual(plan.arena_size, self.plan(layers, sizes).arena_size)
        a, b = plan.offsets[0], plan.offsets[1]
        self.assertTrue(a + 64 <= b or b + 64 <= a)

    def test_overlap_never_grows_the_arena(self):
        rng = np.random.default_rng(7)
        for trial in range(300):
            n = int(rng.integers(3, 12))
            layers, sizes, overlap = [], {}, {}
            for i in range(n):
                if i >= 2 and rng.random() < 0.25:
                    srcs = [int(rng.integers(0, i)), i - 1]
                    sizes[i] = sizes[srcs[0]]
                    if sizes[srcs[1]] != sizes[i]:
                        srcs[1] = srcs[0]
                    layers.append(_rec("Add", srcs, name=f"l{i}"))
                    continue
                srcs = [int(rng.integers(-1, i)) if i else -1]
                sizes[i] = int(rng.integers(4, 200))
                layers.append(_rec("Conv", srcs, name=f"l{i}"))
                if srcs[0] >= 0 and rng.random() < 0.7:
                    overlap[i] = int(rng.integers(0, 2 * max(sizes[i], sizes[srcs[0]])))
            with self.subTest(trial=trial):
                plain = self.plan(layers, sizes)
                plan = self.plan(layers, sizes, overlap=overlap)
                self.assertLessEqual(plan.arena_size, plain.arena_size)

    def test_simulator_catches_a_short_overlap(self):
        """Moving an overlapped output closer to its input than its
        displacement allows must fail both checks."""
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Dense", [1])]
        sizes = {0: 64, 1: 64, 2: 4}
        plan = cg.plan_memory(layers, sizes, overlap={1: 16})
        self.assertEqual(plan.offsets[0] - plan.offsets[1], 16)
        for b in plan.buffers:
            if 1 in b.layers:
                b.offset += 4
        plan.offsets[1] += 4
        self.assertIsNotNone(simulate_plan(layers, sizes, plan, {1: 16}))
        with self.assertRaises(AssertionError):
            cg.check_plan(plan, layers, {1: 16})

    def test_simulator_catches_a_broken_plan(self):
        """The checks above must be able to fail: put every buffer at offset 0."""
        layers = [_rec("Conv", [-1]), _rec("Conv", [0]), _rec("Add", [1, 0]), _rec("Dense", [2])]
        sizes = {0: 16, 1: 16, 2: 16, 3: 4}
        plan = cg.plan_memory(layers, sizes)
        for b in plan.buffers:
            b.offset = 0
        plan.offsets = {i: 0 for i in plan.offsets}
        self.assertIsNotNone(simulate_plan(layers, sizes, plan))
        with self.assertRaises(AssertionError):
            cg.check_plan(plan)


BUILDER_SOURCE = r"""
#include <cstdint>
#include <cstdio>
#include "qaffine.hpp"
#include "qactivations.hpp"
#include "qcalibration.hpp"

int main()
{
    float s_in, s_out, s_b;
    int zp_in, zp_out;
    while (std::scanf("%f %d %f %d %f", &s_in, &zp_in, &s_out, &zp_out, &s_b) == 5)
    {
        int8_t lut[256];
        tinymind::buildQSigmoidLUT(s_in, zp_in, s_out, zp_out, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQTanhLUT(s_in, zp_in, s_out, zp_out, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQGeluLUT(s_in, zp_in, s_out, zp_out, false, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQGeluLUT(s_in, zp_in, s_out, zp_out, true, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQEluLUT(s_in, zp_in, s_out, zp_out, 1.0f, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQEluLUT(s_in, zp_in, s_out, zp_out, 0.3f, lut);
        for (int i = 0; i < 256; ++i) { std::printf("%d ", lut[i]); }
        const tinymind::QAddParams a = tinymind::buildQAddParams(s_in, s_b, s_out);
        std::printf("%d %d %d %d %d %d %d ", a.left_shift, a.input_a_multiplier, a.input_a_shift,
                    a.input_b_multiplier, a.input_b_shift, a.output_multiplier, a.output_shift);
        int32_t m = 0, l = 0, d = 0;
        tinymind::buildQSoftmaxFixedPointParams(s_in, 1.0, m, l, d);
        std::printf("%d %d %d\n", m, l, d);
    }
    return 0;
}
"""


def _compile(src_text, workdir, tag, defines):
    src = os.path.join(workdir, f"{tag}.cpp")
    with open(src, "w") as f:
        f.write(src_text)
    exe = os.path.join(workdir, tag)
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic"] + defines +
                   ["-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + os.path.join(REPO, "include"), "-I" + workdir, src, "-o", exe], check=True)
    return exe


class PaletteClustering(unittest.TestCase):
    """palettize_int8's clustering and pack_palette_indices; numpy only."""

    def test_cluster_1d_is_optimal(self):
        """Over 300 random small sets of codes and counts, _cluster_1d's
        grouping has the least weighted squared error of every assignment of
        the codes to k groups (brute force). Putting the last group's start
        one value late fails it."""
        import itertools
        rng = np.random.default_rng(1)

        def error(values, counts, groups):
            total = 0.0
            for g in set(groups):
                vv = [v for v, gg in zip(values, groups) if gg == g]
                cc = [c for c, gg in zip(counts, groups) if gg == g]
                m = sum(a * b for a, b in zip(vv, cc)) / sum(cc)
                total += sum(c * (v - m) ** 2 for v, c in zip(vv, cc))
            return total

        for _ in range(300):
            u = int(rng.integers(2, 8))
            k = int(rng.integers(1, 5))
            values = sorted(rng.choice(np.arange(-20, 20), u, replace=False).tolist())
            counts = rng.integers(1, 6, u).tolist()
            groups, centers = cg._cluster_1d(values, counts, k)
            self.assertLessEqual(len(centers), k)
            best = min(error(values, counts, list(p)) for p in itertools.product(range(k), repeat=u))
            self.assertAlmostEqual(error(values, counts, list(groups)), best, places=9)

    def test_palettize_int8(self):
        rng = np.random.default_rng(2)
        w = rng.integers(-128, 128, (6, 40)).astype(np.int8)
        previous = None
        for bits in range(1, 8):
            for per_channel in (True, False):
                pal = cg.palettize_int8(w, bits, per_channel)
                self.assertLessEqual(pal.stride, 1 << bits)
                self.assertLess(int(pal.indices.max()), pal.stride)
                self.assertEqual(len(pal.tables), 6 if per_channel else 1)
                for r in range(6):
                    table = pal.tables[r if per_channel else 0]
                    np.testing.assert_array_equal(np.asarray(table)[pal.indices[r]], pal.codes[r])
            err = float(np.abs(cg.palettize_int8(w, bits).codes.astype(int) - w).mean())
            if previous is not None:
                self.assertLessEqual(err, previous)   # a wider index never loses
            previous = err
        # Few enough distinct codes: kept exactly.
        few = np.array([[3, -3, 3, 7], [0, 0, 1, 1]], dtype=np.int8)
        np.testing.assert_array_equal(cg.palettize_int8(few, 2).codes, few)
        with self.assertRaisesRegex(ValueError, "1 to 7"):
            cg.palettize_int8(w, 8)

    def test_pack_palette_indices(self):
        """TFLite Micro's bit order, as packPaletteIndices: element 0 in the
        most significant bits of byte 0, trailing bits 0."""
        self.assertEqual(cg.pack_palette_indices([1, 2], 4), [0x12])
        self.assertEqual(cg.pack_palette_indices([1, 2, 3, 4, 5, 6, 7, 0], 3), [0x29, 0xCB, 0xB8])
        self.assertEqual(cg.pack_palette_indices([1], 3), [0x20])
        self.assertEqual(cg.pack_palette_indices([], 5), [])


@unittest.skipIf(GXX is None, "needs g++")
class OverlapMirror(unittest.TestCase):
    """Runs without onnx: the planner's overlap_displacement equals the
    displacement cpp/qoverlap.hpp asserts in the generated header, for every
    geometry of a small sweep. A layer with one output row once planned at
    0 bytes where the header asks for a whole output row, and its model.hpp
    failed its own static_assert."""

    def test_planner_matches_qoverlap(self):
        checks = []
        for h in range(1, 8):
            for kh in range(1, 5):
                for sh in (1, 2, 3):
                    for pt in (0, 1, 2):
                        for pb in (0, 1):
                            if h + pt + pb < kh:
                                continue
                            for c, w in ((1, 3), (3, 2)):
                                g = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                                     "KernelHeight": kh, "KernelWidth": 1, "StrideH": sh, "StrideW": 1,
                                     "PadTop": pt, "PadBottom": pb, "PadLeft": 0, "PadRight": 0}
                                out_h = (h + pt + pb - kh) // sh + 1
                                pool = _rec("MaxPool", [-1])
                                pool.geometry = g
                                d = cg.overlap_displacement(pool, 1)
                                self.assertIsNotNone(d)
                                checks.append((h, out_h, sh, pt, w * c, w * c, 1, d))
                                if pt >= kh or pb >= kh:
                                    continue
                                dw = _rec("DepthwiseConv", [-1])
                                dw.geometry = g
                                for band in (1, 2, 3):
                                    d = cg.overlap_displacement(dw, 1, band)
                                    if band >= out_h:
                                        self.assertIsNone(d)
                                    else:
                                        checks.append((h, out_h, sh, pt, w * c, w * c, band, d))
        self.assertIn(1, {c[1] for c in checks})
        src = ['#include "qoverlap.hpp"']
        for i, (h, oh, sh, pt, ri, ro, band, d) in enumerate(checks):
            src.append(f"static_assert(tinymind::detail::overlapDisplacement({h}u, {oh}u, {sh}u, {pt}u, {ri}u, "
                       f"{ro}u, {band}u) == {d}u, \"case {i}\");")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mirror.cpp")
            with open(path, "w") as f:
                f.write("\n".join(src) + "\n")
            done = subprocess.run([GXX, "-std=c++14", "-fsyntax-only", "-DTINYMIND_ENABLE_QUANTIZATION=1",
                                   "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                                   path], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[:2000])


@unittest.skipIf(GXX is None, "needs g++")
class BuilderMirrors(unittest.TestCase):
    """Runs without onnx: the constants model.hpp bakes in equal what the
    host-only C++ builders compute for the same scales."""

    def test_luts_and_parameters_match_the_cpp_builders(self):
        rng = np.random.default_rng(11)
        cases = [(0.05, 3, 1 / 256, -128, 0.02), (1 / 16, 0, 1 / 128, 0, 1 / 16), (0.2, -128, 1 / 256, -128, 0.7),
                 (1 / 16, 0, 1 / 8, -5, 0.1)]   # rounding ties
        for _ in range(300):
            cases.append((float(np.float32(10 ** rng.uniform(-3.5, 0))), int(rng.integers(-128, 128)),
                          float(np.float32(10 ** rng.uniform(-3, -1.5))), int(rng.integers(-128, 128)),
                          float(np.float32(10 ** rng.uniform(-3.5, 0)))))
        with tempfile.TemporaryDirectory() as d:
            exe = _compile(BUILDER_SOURCE, d, "builders",
                           ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1"])
            stdin = "".join(f"{a!r} {b} {c!r} {e} {f!r}\n" for a, b, c, e, f in cases)
            out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        rows = out.strip().split("\n")
        self.assertEqual(len(rows), len(cases))
        for (s_in, zp_in, s_out, zp_out, s_b), row in zip(cases, rows):
            v = [int(x) for x in row.split()]
            self.assertEqual(cg.activation_lut("Sigmoid", s_in, zp_in, s_out, zp_out), v[:256], (s_in, zp_in))
            self.assertEqual(cg.activation_lut("Tanh", s_in, zp_in, s_out, zp_out), v[256:512], (s_in, zp_in))
            self.assertEqual(ti.gelu_lut(s_in, zp_in, s_out, zp_out, False), v[512:768], (s_in, zp_in))
            self.assertEqual(ti.gelu_lut(s_in, zp_in, s_out, zp_out, True), v[768:1024], (s_in, zp_in))
            self.assertEqual(ti.elu_lut_tflite(s_in, zp_in, s_out, zp_out), v[1024:1280], (s_in, zp_in))
            self.assertEqual(ti.elu_lut_tflite(s_in, zp_in, s_out, zp_out, 0.3), v[1280:1536], (s_in, zp_in))
            a = cg.qadd_params(s_in, s_b, s_out)
            self.assertEqual([a["left_shift"], a["input_a_multiplier"], a["input_a_shift"], a["input_b_multiplier"],
                              a["input_b_shift"], a["output_multiplier"], a["output_shift"]], v[1536:1543])
            self.assertEqual(list(cg.softmax_params(s_in)), v[1543:1546])


LUT16_SOURCE = r"""
#include <cstdint>
#include <cstdio>
#include "qactivations.hpp"

int main()
{
    double s_in, s_out;
    int zp_in;
    while (std::scanf("%lf %d %lf", &s_in, &zp_in, &s_out) == 3)
    {
        int16_t lut[tinymind::kQActivationLUT16Size];
        tinymind::buildQSigmoidLUT16(s_in, zp_in, s_out, lut);
        for (int i = 0; i < 513; ++i) { std::printf("%d ", lut[i]); }
        tinymind::buildQTanhLUT16(s_in, zp_in, s_out, lut);
        for (int i = 0; i < 513; ++i) { std::printf("%d ", lut[i]); }
        std::printf("\n");
    }
    return 0;
}
"""


@unittest.skipIf(GXX is None, "needs g++")
class Lut16Mirror(unittest.TestCase):
    def test_lut16_matches_the_cpp_builders(self):
        rng = np.random.default_rng(12)
        cases = [(8.0 / 32768, 0, 1.0 / 32768), (6.0 / 32768, 0, 1.0 / 32768), (4.0 / 32768, -16384, 1.0 / 32768)]
        for _ in range(60):
            cases.append((10 ** rng.uniform(-6, -2.5), int(rng.integers(-2000, 2000)), 10 ** rng.uniform(-5, -4)))
        with tempfile.TemporaryDirectory() as d:
            exe = _compile(LUT16_SOURCE, d, "lut16",
                           ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1"])
            stdin = "".join(f"{a!r} {b} {c!r}\n" for a, b, c in cases)
            out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        rows = out.strip().split("\n")
        self.assertEqual(len(rows), len(cases))
        for (s_in, zp_in, s_out), row in zip(cases, rows):
            v = [int(x) for x in row.split()]
            self.assertEqual(cg.activation_lut16("Sigmoid", s_in, zp_in, s_out), v[:513], (s_in, zp_in, s_out))
            self.assertEqual(cg.activation_lut16("Tanh", s_in, zp_in, s_out), v[513:], (s_in, zp_in, s_out))

    def test_int16_grid(self):
        g = cg.int16_grid(1 / 256, -128)  # a ReLU-fused int8 grid: [0, 255 / 256]
        self.assertEqual((g.qmin, g.qmax), (0, 32767))
        self.assertAlmostEqual(g.scale * 32767, 255 / 256)
        g = cg.int16_grid(0.1, 0)  # [-12.8, 12.7]
        self.assertEqual((g.qmin, g.qmax), (-32767, round(12.7 / 12.8 * 32767)))
        self.assertEqual(cg.round_half_away(2.5), 3)
        self.assertEqual(cg.round_half_away(-2.5), -3)
        self.assertEqual(cg.round_half_away(0.49999999999999994), 0)
        self.assertEqual(ti.lround(-0.49999999999999994), 0)
        self.assertEqual(ti.lround(-0.5), -1)
        self.assertEqual(ti.lround(4503599627370497.0), 4503599627370497)  # 2^52 + 1


MODEL_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

int main()
{
    typedef @NS@::ModelActivationType T;
    static T input[@NS@::kModelInputSize];
    static T output[@NS@::kModelOutputSize];
    alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize / sizeof(T) : 1];
    // Garbage in the arena: the model must not read a byte it did not write.
    std::memset(arena, 0x5A, sizeof(arena));
    for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
    {
        int v;
        if (std::scanf("%d", &v) != 1) { return 2; }
        input[i] = static_cast<T>(v);
    }
    @NS@::forward(input, output, arena);
    for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
    {
        std::printf("%d\n", static_cast<int>(output[i]));
    }
    return 0;
}
"""


BLOB_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

// The blob is loaded one byte past an aligned address: bindWeights must not
// need an aligned blob.
static uint8_t storage[(1 << 20) + 1];

int main(int argc, char** argv)
{
    if (argc < 2) { return 4; }
    uint8_t* const blob = storage + 1;
    std::FILE* f = std::fopen(argv[1], "rb");
    if (f == nullptr) { return 5; }
    const std::size_t size = std::fread(blob, 1, sizeof(storage) - 1, f);
    std::fclose(f);
    static @NS@::ModelParams params;
    const tinymind::WeightBlobStatus status = @NS@::bindWeights(blob, size, params);
    if (status != tinymind::WeightBlobStatus::Ok)
    {
        std::printf("%s\n", tinymind::weightBlobStatusName(status));
        return 3;
    }
    typedef @NS@::ModelActivationType T;
    static T input[@NS@::kModelInputSize];
    static T output[@NS@::kModelOutputSize];
    alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize / sizeof(T) : 1];
    std::memset(arena, 0x5A, sizeof(arena));
    for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
    {
        int v;
        if (std::scanf("%d", &v) != 1) { return 2; }
        input[i] = static_cast<T>(v);
    }
    @NS@::forward(params, input, output, arena);
    for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
    {
        std::printf("%d\n", static_cast<int>(output[i]));
    }
    return 0;
}
"""


def compile_blob_model(layers, workdir, tag, palette_bits=None, palette_per_channel=True, extra=()):
    """model.hpp with weights_blob=True, its blob written next to it, and a
    driver that binds a blob named on its command line. Freestanding."""
    model = os.path.join(workdir, f"{tag}_model.hpp")
    generated = cg.emit_model_header(model, tag, layers, "unused.hpp", palette_bits=palette_bits,
                                     palette_per_channel=palette_per_channel, weights_blob=True)
    blob = os.path.join(workdir, f"{tag}.bin")
    with open(blob, "wb") as f:
        f.write(generated.blob.data)
    src = BLOB_DRIVER.replace("@HEADER@", os.path.basename(model)).replace("@NS@", tag)
    exe = _compile(src, workdir, f"{tag}_driver",
                   ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"]
                   + list(extra))
    return exe, generated, blob


def run_blob(exe, blob, q_inputs):
    outs = []
    for q in q_inputs:
        stdin = "\n".join(str(v) for v in q.reshape(-1).tolist()) + "\n"
        res = subprocess.run([exe, blob], input=stdin, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"exit {res.returncode}: {res.stdout.strip()} {res.stderr.strip()}")
        outs.append([int(v) for v in res.stdout.split()])
    return np.array(outs)


def blob_status(exe, blob_bytes, workdir, tag, q_input):
    """bindWeights' refusal for these blob bytes ("ok" if it binds)."""
    path = os.path.join(workdir, f"{tag}.bin")
    with open(path, "wb") as f:
        f.write(blob_bytes)
    stdin = "\n".join(str(v) for v in q_input.reshape(-1).tolist()) + "\n"
    res = subprocess.run([exe, path], input=stdin, capture_output=True, text=True)
    return "ok" if res.returncode == 0 else res.stdout.strip()


def refresh_crcs(data: bytes) -> bytes:
    """Recompute a blob's payload and header CRCs, so that a planted value
    reaches the range checks."""
    import struct
    import zlib
    b = bytearray(data)
    b[16:20] = struct.pack("<I", zlib.crc32(bytes(b[32:])))
    b[28:32] = struct.pack("<I", zlib.crc32(bytes(b[:28])))
    return bytes(b)


def compile_model(layers, workdir, tag, in_place=True, extra=(), int4_dense=False, activation_bits=8,
                  int4_conv=False, palette_bits=None, palette_per_channel=True, overlap=True, row_stream=False):
    """Generate weights.hpp + model.hpp and build a driver around forward().
    Built freestanding (FLOAT=0, STD=0): the generated model must not need
    the host-only builders."""
    weights = os.path.join(workdir, f"{tag}_weights.hpp")
    model = os.path.join(workdir, f"{tag}_model.hpp")
    ti.emit_weights_header(weights, tag, layers)
    generated = cg.emit_model_header(model, tag, layers, os.path.basename(weights), in_place=in_place,
                                     int4_dense=int4_dense, activation_bits=activation_bits,
                                     int4_conv=int4_conv, palette_bits=palette_bits,
                                     palette_per_channel=palette_per_channel, overlap=overlap,
                                     row_stream=row_stream)
    src = MODEL_DRIVER.replace("@HEADER@", os.path.basename(model)).replace("@NS@", tag)
    exe = _compile(src, workdir, f"{tag}_driver",
                   ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"]
                   + list(extra))
    return exe, generated


def run_exes(exes, q_inputs):
    outs = [[] for _ in exes]
    for q in q_inputs:
        stdin = "\n".join(str(v) for v in q.reshape(-1).tolist()) + "\n"
        for k, exe in enumerate(exes):
            out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
            outs[k].append([int(v) for v in out.split()])
    return [np.array(o) for o in outs]


def nhwc_inputs(shape, layer, n=24, seed=7):
    rng = np.random.default_rng(seed)
    s_in, zp_in = layer.input_scale, layer.input_zp
    qs = []
    for i in range(n):
        if i % 2:
            q = np.clip(np.rint(0.5 * rng.standard_normal(shape) / s_in) + zp_in, -128, 127).astype(np.int64)
        else:
            q = rng.integers(-128, 128, size=shape).astype(np.int64)
        qs.append(np.moveaxis(q, 1, -1))
    return qs


if HAVE_STACK:
    class ActNet(nn.Module):
        """Linear -> Sigmoid -> Linear -> Tanh -> Linear: standalone LUT
        activations, which no compute layer absorbs."""

        def __init__(self):
            super().__init__()
            self.a = nn.Linear(6, 8)
            self.b = nn.Linear(8, 8)
            self.c = nn.Linear(8, 4)

        def forward(self, x):
            return self.c(torch.tanh(self.b(torch.sigmoid(self.a(x)))))


@unittest.skipUnless(HAVE_STACK, "needs torch, onnx and onnxruntime")
@unittest.skipIf(GXX is None, "needs g++")
class ModelCodegen(unittest.TestCase):
    """model.hpp must compute exactly what a hand-wired program computes from
    the same records, with every activation in one planned arena."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_graph(self, fmt, per_channel, softmax):
        torch.manual_seed(1)
        tag = f"cg_res_{fmt}_{int(per_channel)}_{int(softmax)}"
        path = export_and_quantize(ResNetish(softmax), GRAPH_INPUT_SHAPE, self.workdir, fmt, per_channel, tag)
        layers = ti.parse_onnx_model(path)
        hand = compile_graph_harness(layers, self.workdir, tag + "_hand")
        exes = {}
        plans = {}
        for in_place in (True, False):
            exes[in_place], gen = compile_model(layers, self.workdir, f"{tag}_{int(in_place)}", in_place)
            plans[in_place] = gen.plan
            self.assertIsNone(simulate_plan(layers, gen.sizes, gen.plan, gen.overlap))
        want, got, got_no_in_place = run_exes([hand, exes[True], exes[False]],
                                              nhwc_inputs(GRAPH_INPUT_SHAPE, layers[0]))
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got_no_in_place, want)
        self.assertGreater(len(np.unique(want)), 4, "outputs must vary, or the comparison is empty")
        p = plans[True]
        print(f"\n  model.hpp residual {fmt:9s} per_channel={per_channel!s:5s} softmax={softmax!s:5s}: "
              f"arena {p.arena_size} B (unshared {p.unshared_size} B, busiest layer {p.lower_bound} B, "
              f"no in-place {plans[False].arena_size} B), bit-exact with hand wiring")
        self.assertLess(p.arena_size, p.unshared_size)
        # The first convolution's output and the pooled copy of it are live
        # together and no plan can do better; the Add writes over its input.
        self.assertEqual(p.arena_size, p.lower_bound)
        self.assertEqual(len(p.buffers), len(plans[False].buffers) - 1, "the residual Add should run in place")

    def test_residual_qdq_per_tensor(self):
        self.check_graph("QDQ", False, False)

    def test_residual_qdq_per_channel(self):
        self.check_graph("QDQ", True, False)

    def test_residual_qoperator_per_tensor(self):
        self.check_graph("QOperator", False, False)

    def test_residual_qoperator_per_channel(self):
        self.check_graph("QOperator", True, True)

    def test_residual_softmax_qdq(self):
        self.check_graph("QDQ", False, True)

    def test_fomo_per_pixel_softmax(self):
        # A softmax over the channels of a [1, C, H, W] map runs once per
        # pixel: tinymind's NHWC rows. Against ONNX Runtime's float output.
        class FomoNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(1, 8, 3, stride=2, padding=1)
                self.b = nn.Conv2d(8, 16, 3, stride=2, padding=1)
                self.c = nn.Conv2d(16, 4, 1)

            def forward(self, x):
                return torch.softmax(self.c(torch.relu(self.b(torch.relu(self.a(x))))), dim=1)
        shape = (1, 1, 16, 12)
        for fmt in ("QDQ", "QOperator"):
            torch.manual_seed(4)
            tag = f"cg_fomo_{fmt}"
            path = export_and_quantize(FomoNet(), shape, self.workdir, fmt, False, tag)
            layers = ti.parse_onnx_model(path)
            self.assertEqual(layers[-1].op_type, "Softmax")
            self.assertEqual(layers[-1].geometry, {"Rows": 12, "Height": 4, "Width": 3})
            exe, gen = compile_model(layers, self.workdir, tag)
            qs = nhwc_inputs(shape, layers[0])
            (got,) = run_exes([exe], qs)
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            ref = []
            for q in qs:
                x = ((np.transpose(q, (0, 3, 1, 2)) - layers[0].input_zp) * layers[0].input_scale).astype(np.float32)
                ref.append(np.transpose(sess.run(None, {sess.get_inputs()[0].name: x})[0], (0, 2, 3, 1)).reshape(-1))
            diff = np.abs((got + 128) / 256.0 - np.array(ref))
            self.assertLessEqual(diff.max(), 3 / 256, fmt)
            # Every cell's probabilities sum to one: a softmax over the whole
            # map would leave each cell's sum far below it.
            sums = (got.reshape(len(qs), 12, 4) + 128).sum(axis=2)
            self.assertTrue(np.all(np.abs(sums - 256) <= 4), fmt)

    def test_reconstruction_error(self):
        # modelReconstructionError() on a convolutional autoencoder of
        # 3-channel maps, against its definition on ONNX Runtime's grids;
        # and the order check: the same maps against a vector are refused.
        class MapAutoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(3, 6, 3, stride=2, padding=1)
                self.b = nn.ConvTranspose2d(6, 3, 2, stride=2)

            def forward(self, x):
                return self.b(torch.relu(self.a(x)))

        class FlatDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(3, 4, 3, stride=2, padding=1)
                self.b = nn.Linear(4 * 4 * 3, 8 * 6 * 3)

            def forward(self, x):
                return self.b(torch.relu(self.a(x)).flatten(1))
        shape = (1, 3, 8, 6)
        torch.manual_seed(6)
        path = export_and_quantize(MapAutoencoder(), shape, self.workdir, "QDQ", True, "cg_recon")
        weights = os.path.join(self.workdir, "cg_recon_weights.hpp")
        model = os.path.join(self.workdir, "cg_recon_model.hpp")
        layers, gen = cg.import_onnx_model_with_code(path, weights, model, "cg_recon", reconstruction=True)
        src = MODEL_DRIVER.replace("@HEADER@", "cg_recon_model.hpp").replace("@NS@", "cg_recon")
        marker = "    return 0;\n}"
        self.assertIn(marker, src)
        head, tail = src.rsplit(marker, 1)
        src = head + '    std::printf("\\n%u\\n", static_cast<unsigned>(' \
            "cg_recon::modelReconstructionError(input, output)));\n" + marker + tail
        exe = _compile(src, self.workdir, "cg_recon_driver",
                       ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"])
        qs = nhwc_inputs(shape, layers[0])
        (got,) = run_exes([exe], qs)
        first, last = layers[0], layers[-1]
        x = np.array(qs).reshape(len(qs), -1)
        outputs, scores = got[:, :-1], got[:, -1]
        self.assertEqual(outputs.shape, x.shape)
        e = ((x - first.input_zp) * first.input_scale - (outputs - last.output_zp) * last.output_scale)
        want = np.minimum(65535.0, 256.0 * np.sqrt((e ** 2).mean(axis=1)) / last.output_scale)
        self.assertLessEqual(np.abs(scores - want).max(), 9.1)
        # The untrained model's output range is narrow, so the 12 inputs that
        # fill the int8 grid saturate the score; the other 12 do not.
        self.assertGreater(len(np.unique(scores)), 10)
        self.assertLess(np.sort(scores)[10], 65535)
        mirror, _ = cg.reconstruction_scores(x, outputs, *gen.reconstruction)
        np.testing.assert_array_equal(mirror, scores)

        path = export_and_quantize(FlatDecoder(), shape, self.workdir, "QDQ", True, "cg_recon_flat")
        with self.assertRaisesRegex(ValueError, "NHWC order but a vector in the graph's order"):
            cg.import_onnx_model_with_code(path, weights, model, "cg_recon_flat", reconstruction=True)

        # A one-channel map against a vector keeps one order: accepted.
        class OneChannel(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(1, 4, 3, stride=2, padding=1)
                self.b = nn.Linear(4 * 4 * 3, 8 * 6)

            def forward(self, x):
                return self.b(torch.relu(self.a(x)).flatten(1))
        path = export_and_quantize(OneChannel(), (1, 1, 8, 6), self.workdir, "QDQ", True, "cg_recon_one")
        _, gen = cg.import_onnx_model_with_code(path, weights, model, "cg_recon_one", reconstruction=True)
        self.assertIsNotNone(gen.reconstruction)

    def test_reconstruction_multiplier(self):
        # reconstruction_multiplier() against buildQReconstructionError(), and
        # what both refuse (0 here).
        rng = np.random.default_rng(11)
        pairs = [(8.0, 1.0), (8.00001, 1.0), (16.0, 1.0), (2.0 ** -21, 1.0), (2.0 ** -22, 1.0), (0.0, 1.0),
                 (1.0, 0.0), (0.1, 0.15)]
        pairs += [(float(a), float(b)) for a, b in np.exp(rng.uniform(-6.0, 0.0, (200, 2)))]
        rows = ", ".join(f"{{{a!r}f, {b!r}f}}" for a, b in pairs)
        src = ('#include "qanomaly.hpp"\n#include <cstdio>\n'
               f"static const float kPairs[{len(pairs)}][2] = {{{rows}}};\n"
               "int main()\n{\n    for (const auto& p : kPairs)\n    {\n"
               "        tinymind::QReconstructionError<int8_t> model = {0, 0, 0};\n"
               "        tinymind::buildQReconstructionError(p[0], 0, p[1], 0, model);\n"
               '        std::printf("%d\\n", static_cast<int>(model.multiplier));\n    }\n    return 0;\n}\n')
        exe = _compile(src, self.workdir, "recon_multiplier",
                       ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1"])
        built = [int(v) for v in subprocess.run([exe], check=True, capture_output=True, text=True).stdout.split()]

        def mirrored(a, b):
            try:
                return cg.reconstruction_multiplier(a, b)
            except ValueError:
                return 0
        self.assertEqual([mirrored(a, b) for a, b in pairs], built)
        self.assertEqual([v == 0 for v in built[:8]], [False, True, True, False, True, True, True, False])
        self.assertGreater(len([v for v in built if v]), 150)

    def test_softmax_over_a_maps_width_is_refused(self):
        class WidthSoftmax(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(1, 4, 3, padding=1)

            def forward(self, x):
                return torch.softmax(self.a(x), dim=3)
        path = export_and_quantize(WidthSoftmax(), (1, 1, 6, 5), self.workdir, "QDQ", False, "cg_wsoftmax")
        with self.assertRaisesRegex(ValueError, "axis 3 of a 4-D map"):
            ti.parse_onnx_model(path)

    def test_chain_matches_hand_wiring(self):
        for fmt, per_channel in (("QDQ", False), ("QOperator", True)):
            tag = f"cg_chain_{fmt}_{int(per_channel)}"
            torch.manual_seed(0)
            path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, fmt, per_channel, tag)
            layers = ti.parse_onnx_model(path)
            hand = compile_harness(layers, self.workdir, tag + "_hand")
            exe, gen = compile_model(layers, self.workdir, tag)
            want, got = run_exes([hand, exe], nhwc_inputs(INPUT_SHAPE, layers[0]))
            np.testing.assert_array_equal(got, want, err_msg=fmt)
            self.assertIsNone(simulate_plan(layers, gen.sizes, gen.plan, gen.overlap))
            # The second convolution writes over the first one's output, which
            # dies there; apart, the two take the arena.
            self.assertEqual([i for i, _, _ in gen.overlapped], [1])
            self.assertLess(gen.plan.arena_size, gen.sizes[0] + gen.sizes[1])
            apart_exe, apart = compile_model(layers, self.workdir, tag + "_apart", overlap=False)
            (got_apart,) = run_exes([apart_exe], nhwc_inputs(INPUT_SHAPE, layers[0]))
            np.testing.assert_array_equal(got_apart, want, err_msg=fmt)
            self.assertEqual(apart.overlapped, [])
            self.assertEqual(apart.plan.arena_size, gen.sizes[0] + gen.sizes[1])

    def test_banded_overlap_matches_hand_wiring(self):
        """overlap="all": the depthwise and pointwise layers that overlap
        their dying input run in bands of rows, per tensor and per channel,
        bit-exact with the hand-wired program."""
        for fmt, per_channel in (("QDQ", False), ("QOperator", True)):
            tag = f"cg_band_{fmt}_{int(per_channel)}"
            torch.manual_seed(4)
            path = export_and_quantize(ChainNet(False), CHAIN_INPUT_SHAPE, self.workdir, fmt, per_channel, tag)
            layers = ti.parse_onnx_model(path)
            hand = compile_graph_harness(layers, self.workdir, tag + "_hand")
            exe, gen = compile_model(layers, self.workdir, tag, overlap="all")
            _, conv = compile_model(layers, self.workdir, tag + "_conv")
            want, got = run_exes([hand, exe], nhwc_inputs(CHAIN_INPUT_SHAPE, layers[0]))
            np.testing.assert_array_equal(got, want, err_msg=fmt)
            self.assertIsNone(simulate_plan(layers, gen.sizes, gen.plan, gen.overlap))
            self.assertTrue(gen.banded, fmt)
            self.assertEqual(conv.banded, {})
            self.assertLessEqual(gen.plan.arena_size, conv.plan.arena_size)
            with open(os.path.join(self.workdir, f"{tag}_model.hpp")) as f:
                text = f.read()
            self.assertEqual(text.count("tinymind::QBanded<"), len(gen.banded))

    def test_row_streamed_stage_matches_hand_wiring(self):
        """row_stream: every stage length the chain allows (a convolution, a
        max pool, depthwise and pointwise layers and two average pools, the
        last global), and the one the planner picks, compute what the model
        computes without a stage (and the hand-wired program), with the
        stage's inner outputs in windows of the rows their readers read at
        once."""
        for fmt, per_channel, variant in (("QDQ", False, False), ("QOperator", True, True)):
            tag = f"cg_rows_{fmt}_{int(per_channel)}"
            torch.manual_seed(5)
            path = export_and_quantize(ChainNet(False, variant), CHAIN_INPUT_SHAPE, self.workdir, fmt,
                                       per_channel, tag)
            layers = ti.parse_onnx_model(path)
            kinds = [l.op_type for l in layers]
            self.assertEqual(kinds, ["Conv", "MaxPool", "DepthwiseConv", "Conv", "AveragePool", "AveragePool",
                                     "Dense"], fmt)
            self.assertEqual(cg.row_stream_prefix(layers), 6)
            hand = compile_graph_harness(layers, self.workdir, tag + "_hand")
            qs = nhwc_inputs(CHAIN_INPUT_SHAPE, layers[0])
            exes, gens = [], []
            for n in range(2, 7):
                exe, gen = compile_model(layers, self.workdir, f"{tag}_{n}", row_stream=n)
                exes.append(exe)
                gens.append(gen)
                self.assertEqual(gen.row_stream, n)
            auto_exe, auto = compile_model(layers, self.workdir, tag + "_auto", row_stream=True)
            plain_exe, plain = compile_model(layers, self.workdir, tag + "_plain")
            outs = run_exes([plain_exe, hand, auto_exe] + exes, qs)
            if not variant:
                # The hand-wired harness pools without padding.
                np.testing.assert_array_equal(outs[0], outs[1], err_msg=fmt)
            np.testing.assert_array_equal(outs[2], outs[0], err_msg=f"{fmt}: the planner's stage")
            for n, got in zip(range(2, 7), outs[3:]):
                np.testing.assert_array_equal(got, outs[0], err_msg=f"{fmt}: stage of {n} layers")
            self.assertGreater(len(np.unique(outs[0])), 10, fmt)
            # The convolution's 8x12x6 output lives in a window of the max
            # pool's rows: 2 (3 with the variant's 3x3 pool).
            self.assertEqual(gens[0].row_windows, {0: 3 if variant else 2})
            # The depthwise layer reads 3 rows, the pointwise one 1, the 2x2
            # average pool 2 and the global one all 2 of its input's rows.
            self.assertEqual(gens[-1].row_windows, {0: 3 if variant else 2, 1: 3, 2: 1, 3: 2, 4: 2})
            g = layers[1].geometry
            window = gens[0].row_windows[0] * g["InputWidth"] * g["InputChannels"]
            self.assertEqual(gens[0].plan.buffers[[0 in b.layers for b in gens[0].plan.buffers].index(True)].size,
                             cg._align(window, 4))
            # The planner streams only when that makes the arena smaller.
            self.assertLessEqual(auto.plan.arena_size, plain.plan.arena_size)
            best = min([plain.plan.arena_size] + [x.plan.arena_size for x in gens])
            self.assertEqual(auto.plan.arena_size, best)
            if auto.row_stream:
                self.assertLess(auto.plan.arena_size, plain.plan.arena_size)
            with open(os.path.join(self.workdir, f"{tag}_6_model.hpp")) as f:
                text = f.read()
            # Five windows, in forward() and again in forwardLayer(0).
            self.assertEqual(text.count("tinymind::QRowWindow<"), 10)
            self.assertIn("kModelRowStreamLayers = 6;", text)

    def test_row_stream_refusals(self):
        torch.manual_seed(5)
        tag = "cg_rows_refused"
        path = export_and_quantize(ChainNet(False), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", False, tag)
        layers = ti.parse_onnx_model(path)
        model = os.path.join(self.workdir, f"{tag}_model.hpp")
        with self.assertRaisesRegex(ValueError, "only the first 6 layers"):
            cg.emit_model_header(model, tag, layers, "w.hpp", row_stream=7)
        with self.assertRaisesRegex(ValueError, "layer count of at least 2"):
            cg.emit_model_header(model, tag, layers, "w.hpp", row_stream=1)
        with self.assertRaisesRegex(ValueError, "row_stream covers int8 models"):
            cg.emit_model_header(model, tag, layers, "w.hpp", row_stream=True, weights_blob=True)
        # A branch ends the chain: ResNetish's first output feeds an Add too.
        torch.manual_seed(1)
        path = export_and_quantize(ResNetish(True), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", True, tag + "_res")
        res = ti.parse_onnx_model(path)
        n = cg.row_stream_prefix(res)
        self.assertLess(n, len(res) - 1)
        self.assertTrue(n == len(res) - 1 or any(n - 1 in l.sources for l in res[n + 1:]) or
                        res[n].op_type not in cg.ROW_STREAM_OPS or list(res[n].sources) != [n - 1])

    def test_row_stream_window_rows(self):
        def layer(h, kh, sh, pt, pb):
            return types.SimpleNamespace(op_type="Conv", geometry={
                "InputHeight": h, "KernelHeight": kh, "StrideH": sh, "PadTop": pt, "PadBottom": pb})
        self.assertEqual(cg.row_stream_window_rows(layer(48, 3, 1, 1, 1)), 3)
        self.assertEqual(cg.row_stream_window_rows(layer(48, 1, 1, 0, 0)), 1)
        self.assertEqual(cg.row_stream_window_rows(layer(48, 3, 2, 0, 1)), 3)
        self.assertEqual(cg.row_stream_window_rows(layer(2, 5, 1, 2, 2)), 2)   # the kernel overhangs the input
        self.assertEqual(cg.row_stream_window_rows(layer(10, 2, 3, 0, 0)), 2)  # stride past the kernel

    def test_lut_activations_match_onnx_runtime(self):
        for fmt in ("QDQ", "QOperator"):
            tag = f"cg_act_{fmt}"
            torch.manual_seed(2)
            path = export_and_quantize(ActNet(), (1, 6), self.workdir, fmt, False, tag)
            layers = ti.parse_onnx_model(path)
            kinds = [l.op_type for l in layers]
            self.assertIn("Sigmoid", kinds, f"{fmt}: {kinds}")
            self.assertIn("Tanh", kinds, f"{fmt}: {kinds}")
            exe, gen = compile_model(layers, self.workdir, tag)
            # Both activations overwrite the dense output they read.
            self.assertEqual(len(gen.plan.buffers), 2, f"{fmt}: {gen.plan.buffers}")
            ref, got = run_both(path, layers, exe, calibration_like=True)
            diff = np.abs(ref - got)
            print(f"\n  model.hpp sigmoid/tanh {fmt:9s}: max |ort - tinymind| = {diff.max()} LSB, "
                  f"{100 * np.mean(diff == 0):.1f}% exact, arena {gen.plan.arena_size} B")
            self.assertLessEqual(int(diff.max()), 2)
            self.assertGreater(len(np.unique(ref)), 4)

    def test_sanitizers_and_a_short_arena(self):
        """Under ASan and UBSan the model runs clean in exactly
        kModelArenaSize bytes, and ASan reports an arena one alignment step
        short (the arena in the driver is a static array of that size)."""
        torch.manual_seed(1)
        tag = "cg_asan"
        path = export_and_quantize(ResNetish(True), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", True, tag)
        layers = ti.parse_onnx_model(path)
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        exe, gen = compile_model(layers, self.workdir, tag, extra=flags)
        hand = compile_graph_harness(layers, self.workdir, tag + "_hand")
        q = nhwc_inputs(GRAPH_INPUT_SHAPE, layers[0], n=4)
        want, got = run_exes([hand, exe], q)
        np.testing.assert_array_equal(got, want)
        model = os.path.join(self.workdir, f"{tag}_model.hpp")
        text = open(model).read()
        size = f"kModelArenaSize      = {gen.plan.arena_size};"
        self.assertIn(size, text)
        with open(model, "w") as f:
            f.write(text.replace(size, f"kModelArenaSize      = {gen.plan.arena_size - 4};"))
        src = MODEL_DRIVER.replace("@HEADER@", os.path.basename(model)).replace("@NS@", tag)
        short = _compile(src, self.workdir, f"{tag}_short",
                         ["-DTINYMIND_ENABLE_QUANTIZATION=1"] + flags)
        stdin = "\n".join(str(v) for v in q[0].reshape(-1).tolist()) + "\n"
        res = subprocess.run([short], input=stdin, capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("AddressSanitizer", res.stderr)

    def test_int4_dense_is_exact_when_int4_can_hold_the_weights(self):
        """Clamp each dense layer's int8 weights to -7..7 with a 7 in every
        row: then the int4 scale equals the int8 one, every code and bias is
        unchanged, and the int4 model must equal the int8 model bit for bit.
        That checks the packing order (including rows that start mid-byte,
        the residual model's dense layer has 5 inputs), the biases and the
        requantizers end to end."""
        cases = ((ConvNet(), INPUT_SHAPE, 0), (ResNetish(False), GRAPH_INPUT_SHAPE, 1))
        for k, (net, shape, seed) in enumerate(cases):
            torch.manual_seed(seed)
            tag = f"cg_i4x_{k}"
            path = export_and_quantize(net, shape, self.workdir, "QDQ", True, tag)
            layers = ti.parse_onnx_model(path)
            dense = [l for l in layers if l.op_type == "Dense"]
            self.assertTrue(dense)
            for l in dense:
                w = np.clip(l.weight.astype(np.int64), -7, 7)
                for o in range(w.shape[0]):
                    j = int(np.argmax(np.abs(w[o])))
                    w[o, j] = 7 if w[o, j] >= 0 else -7
                l.weight = w.astype(np.int8)
                q4 = cg.requantize_dense_int4(l)
                np.testing.assert_array_equal(q4.codes, l.weight)
                self.assertEqual(q4.multipliers, l.multipliers if l.per_channel else l.multipliers * w.shape[0])
            exe8, g8 = compile_model(layers, self.workdir, tag + "_8")
            exe4, g4 = compile_model(layers, self.workdir, tag + "_4", int4_dense=True)
            want, got = run_exes([exe8, exe4], nhwc_inputs(shape, layers[0]))
            np.testing.assert_array_equal(got, want)
            saved = sum(l.weight.size - (l.weight.size + 1) // 2 for l in dense)
            self.assertEqual(g8.weight_bytes - g4.weight_bytes, saved)

    def test_int4_conv_is_exact_when_int4_can_hold_the_weights(self):
        """The same with every weight layer in int4: Conv (the 1x1 ones
        too), depthwise and dense weights clamped to -7..7 with a 7 in every
        output channel keep their scales, so int4_dense + int4_conv must
        reproduce the int8 model bit for bit, per-channel and per-tensor."""
        cases = ((ConvNet(), INPUT_SHAPE, 0, True), (ResNetish(False), GRAPH_INPUT_SHAPE, 1, True),
                 (ResNetish(False), GRAPH_INPUT_SHAPE, 2, False))
        for k, (net, shape, seed, per_channel) in enumerate(cases):
            torch.manual_seed(seed)
            tag = f"cg_i4c_{k}"
            path = export_and_quantize(net, shape, self.workdir, "QDQ", per_channel, tag)
            layers = ti.parse_onnx_model(path)
            weighted = [l for l in layers if l.op_type in ("Conv", "DepthwiseConv", "Dense")]
            self.assertTrue(any(l.op_type == "Conv" for l in weighted))
            for l in weighted:
                w = np.clip(l.weight.astype(np.int64), -7, 7).reshape(l.weight.shape[0], -1)
                for o in range(w.shape[0]):
                    j = int(np.argmax(np.abs(w[o])))
                    w[o, j] = 7 if w[o, j] >= 0 else -7
                # Per-tensor layers too: with a 7 in every channel each int4
                # scale equals the one int8 scale.
                l.weight = w.reshape(l.weight.shape).astype(np.int8)
                q4 = cg.requantize_int4(l)
                np.testing.assert_array_equal(q4.codes, l.weight)
            exe8, g8 = compile_model(layers, self.workdir, tag + "_8")
            exe4, g4 = compile_model(layers, self.workdir, tag + "_4", int4_dense=True, int4_conv=True)
            self.assertEqual(len(g4.int4_layers), len(weighted))
            want, got = run_exes([exe8, exe4], nhwc_inputs(shape, layers[0]))
            np.testing.assert_array_equal(got, want)
            saved = sum(l.weight.size - (l.weight.size + 1) // 2 for l in weighted)
            self.assertEqual(g8.weight_bytes - g4.weight_bytes, saved)

    def test_palette_is_exact_when_the_palette_can_hold_the_weights(self):
        """Snap every weight layer's int8 codes to 2^bits values per output
        channel (or per tensor): palettization then moves no code, and the
        palettized model must equal the int8 model bit for bit, with every
        layer kind (Conv, the 1x1 ones too, depthwise, dense), both table
        modes and several widths, including ones whose rows start mid-byte."""
        cases = ((ConvNet(), INPUT_SHAPE, 0, True, 4, True), (ResNetish(False), GRAPH_INPUT_SHAPE, 1, True, 3, True),
                 (ResNetish(False), GRAPH_INPUT_SHAPE, 2, False, 2, False), (ConvNet(), INPUT_SHAPE, 3, True, 5, False))
        for k, (net, shape, seed, per_channel, bits, table_per_channel) in enumerate(cases):
            torch.manual_seed(seed)
            tag = f"cg_pal_{k}"
            path = export_and_quantize(net, shape, self.workdir, "QDQ", per_channel, tag)
            layers = ti.parse_onnx_model(path)
            weighted = [l for l in layers if l.op_type in ("Conv", "DepthwiseConv", "Dense")]
            self.assertTrue({"Conv", "Dense"} <= {l.op_type for l in weighted})
            for l in weighted:
                snapped = cg.palettize_int8(l.weight, bits, table_per_channel)
                l.weight = snapped.codes
                again = cg.palettize_int8(l.weight, bits, table_per_channel)
                np.testing.assert_array_equal(again.codes, l.weight)
            exe8, g8 = compile_model(layers, self.workdir, tag + "_8")
            exep, gp = compile_model(layers, self.workdir, tag + "_p", palette_bits=bits,
                                     palette_per_channel=table_per_channel)
            self.assertEqual(len(gp.palette_layers), len(weighted))
            want, got = run_exes([exe8, exep], nhwc_inputs(shape, layers[0]))
            np.testing.assert_array_equal(got, want)
            # Packed indices plus tables per palettized layer; records that
            # keep int8 weights (an average pool's) count as before. On these
            # small layers the tables can outweigh the saving, so only the
            # byte count is pinned, not a saving.
            others = g8.weight_bytes - sum(int(l.weight.size) for l in weighted)
            expected = others + sum((pal.indices.size * bits + 7) // 8 + len(pal.tables) * pal.stride
                                    for pal in gp.palette_layers.values())
            self.assertEqual(gp.weight_bytes, expected)

    def test_palette_tracks_onnx_runtime(self):
        """Real clustering of trained weights: 4-bit palettes per channel stay
        close to ONNX Runtime, and closer than 2-bit ones."""
        torch.manual_seed(0)
        tag = "cg_palr"
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True, tag)
        layers = ti.parse_onnx_model(path)
        corr = {}
        for bits in (2, 4):
            exe, g = compile_model(layers, self.workdir, f"{tag}_{bits}", palette_bits=bits)
            ref, got = run_both(path, layers, exe, calibration_like=True)
            err = np.abs(ref - got)
            corr[bits] = float(np.corrcoef(ref.reshape(-1), got.reshape(-1))[0, 1])
            print(f"\n  {bits}-bit palettes: mean |ort - tinymind| {err.mean():.2f} LSB, max {err.max()} LSB, "
                  f"correlation {corr[bits]:.4f}, weights {g.weight_bytes} bytes")
        self.assertGreater(corr[4], 0.97)
        self.assertGreater(corr[4], corr[2])

    def test_blob_model_equals_constexpr_model(self):
        """weights_blob=True moves every trained value into the blob: bound,
        the model must compute exactly what the constexpr model computes,
        over every record kind the int8 generator emits (Conv, 1x1 Conv,
        depthwise, dense per-channel and per-tensor, max, average and global
        average pooling, Add, Softmax, Sigmoid, Tanh) and with palettized
        weights. One build runs under ASan and UBSan."""
        cases = ((ConvNet(), INPUT_SHAPE, True, None, ()), (ResNetish(False), GRAPH_INPUT_SHAPE, False, None, ()),
                 (ResNetish(True), GRAPH_INPUT_SHAPE, True, None, ("-fsanitize=address,undefined",
                                                                   "-fno-sanitize-recover=all")),
                 (ActNet(), (1, 6), False, None, ()), (ResNetish(False), GRAPH_INPUT_SHAPE, True, 3, ()))
        for k, (net, shape, per_channel, bits, extra) in enumerate(cases):
            torch.manual_seed(k)
            tag = f"cg_blob_{k}"
            path = export_and_quantize(net, shape, self.workdir, "QDQ", per_channel, tag)
            layers = ti.parse_onnx_model(path)
            exe_c, _ = compile_model(layers, self.workdir, tag + "_c", palette_bits=bits)
            exe_b, gb, blob = compile_blob_model(layers, self.workdir, tag + "_b", palette_bits=bits, extra=extra)
            qs = nhwc_inputs(shape, layers[0]) if len(shape) == 4 else [
                np.random.default_rng(i).integers(-128, 128, size=shape) for i in range(16)]
            want = run_exes([exe_c], qs)[0]
            got = run_blob(exe_b, blob, qs)
            np.testing.assert_array_equal(got, want)
            self.assertEqual(len(gb.blob.data), 32 + gb.blob.payload_size)

    def test_blob_from_a_retrained_model_binds(self):
        """The point of a blob: code generated from one training run, bound
        to the blob of another run of the same architecture, computes exactly
        what the second run's own constexpr model computes. A blob for a
        different architecture is refused by weights_blob() when given the
        code's layout hash, and by bindWeights() on the device."""
        torch.manual_seed(11)
        a = ti.parse_onnx_model(export_and_quantize(ResNetish(False), GRAPH_INPUT_SHAPE, self.workdir, "QDQ",
                                                    True, "cg_blob_ra"))
        torch.manual_seed(12)
        b = ti.parse_onnx_model(export_and_quantize(ResNetish(False), GRAPH_INPUT_SHAPE, self.workdir, "QDQ",
                                                    True, "cg_blob_rb"))
        self.assertFalse(np.array_equal(a[0].weight, b[0].weight))
        exe_a, ga, _ = compile_blob_model(a, self.workdir, "cg_blob_ca")
        blob_b = cg.weights_blob(b, layout_hash=ga.blob.layout_hash, model_version=7)
        path_b = os.path.join(self.workdir, "cg_blob_b.bin")
        with open(path_b, "wb") as f:
            f.write(blob_b.data)
        exe_cb, _ = compile_model(b, self.workdir, "cg_blob_cb")
        qs = nhwc_inputs(GRAPH_INPUT_SHAPE, b[0])
        np.testing.assert_array_equal(run_blob(exe_a, path_b, qs), run_exes([exe_cb], qs)[0])
        # A different architecture.
        torch.manual_seed(0)
        other = ti.parse_onnx_model(export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True,
                                                        "cg_blob_rx"))
        with self.assertRaisesRegex(ValueError, "layout hash"):
            cg.weights_blob(other, layout_hash=ga.blob.layout_hash)
        q0 = qs[0]
        self.assertEqual(blob_status(exe_a, cg.weights_blob(other).data, self.workdir, "cg_blob_x", q0),
                         "layout mismatch")
        # Palettized weights are a different layout too.
        self.assertEqual(blob_status(exe_a, cg.weights_blob(b, palette_bits=4).data, self.workdir, "cg_blob_x",
                                     q0), "layout mismatch")

    def test_blob_corruption_is_refused(self):
        """Every check bindWeights() makes, each by a planted defect: a
        flipped payload or header bit, a short blob, a wrong magic or format
        version, and, with the CRCs recomputed so the blob gets as far as
        the range checks, a requantizer shift of 40, a negative multiplier,
        qmin above qmax and an Add left shift of 31."""
        import struct
        torch.manual_seed(5)
        layers = ti.parse_onnx_model(export_and_quantize(ResNetish(False), GRAPH_INPUT_SHAPE, self.workdir,
                                                         "QDQ", True, "cg_blob_k"))
        exe, g, _ = compile_blob_model(layers, self.workdir, "cg_blob_k")
        good = g.blob.data
        q0 = nhwc_inputs(GRAPH_INPUT_SHAPE, layers[0])[0]
        self.assertEqual(blob_status(exe, good, self.workdir, "cg_blob_k0", q0), "ok")
        fields = cg._blob_model_fields(layers) + [f for bl in cg._blob_layers(layers) for f in bl.fields]
        offsets, _ = cg._blob_offsets(fields)
        at = {f.name: 32 + off for f, off in zip(fields, offsets)}
        rq = next(f.name for f in fields if f.kind == "rqa")
        add_shift = next(f.name for f in fields if f.name.endswith("_left_shift"))

        def flip(i):
            b = bytearray(good)
            b[i] ^= 1
            return bytes(b)

        def put(i, fmt, *v):
            b = bytearray(good)
            b[i:i + struct.calcsize(fmt)] = struct.pack(fmt, *v)
            return refresh_crcs(bytes(b))

        cases = ((flip(len(good) - 5), "bad payload CRC"), (flip(20), "bad header CRC"),
                 (good[:-1], "too small"), (good[:20], "too small"), (b"XMWB" + good[4:], "bad magic"),
                 (put(4, "<H", 2), "unsupported version"),
                 (put(at[rq] + 4, "<i", 40), "parameter out of range"),
                 (put(at[rq], "<i", -5), "parameter out of range"),
                 (put(at[rq] + 9, "<bb", 120, 100), "parameter out of range"),
                 (put(at[add_shift], "<i", 31), "parameter out of range"),
                 (put(at["input_zero_point"], "<i", 200), "parameter out of range"))
        for k, (data, want) in enumerate(cases):
            self.assertEqual(blob_status(exe, data, self.workdir, f"cg_blob_k{k + 1}", q0), want, f"case {k}")

    def test_blob_refuses_what_it_cannot_carry(self):
        torch.manual_seed(0)
        layers = ti.parse_onnx_model(export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True,
                                                         "cg_blobx"))
        out = os.path.join(self.workdir, "cg_blobx_model.hpp")
        for kwargs in ({"int4_dense": True}, {"int4_conv": True}, {"activation_bits": 16}, {"streaming": True}):
            with self.assertRaisesRegex(ValueError, "weights_blob"):
                cg.emit_model_header(out, "x", layers, "w.hpp", weights_blob=True, **kwargs)

    def test_palette_refuses_what_it_cannot_run(self):
        torch.manual_seed(0)
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True, "cg_palx")
        layers = ti.parse_onnx_model(path)
        out = os.path.join(self.workdir, "cg_palx_model.hpp")
        for kwargs, needle in (({"palette_bits": 0}, "1 to 7"), ({"palette_bits": 8}, "1 to 7"),
                               ({"palette_bits": 4, "int4_dense": True}, "int4"),
                               ({"palette_bits": 4, "activation_bits": 16}, "activation_bits=16")):
            with self.assertRaisesRegex(ValueError, needle):
                cg.emit_model_header(out, "x", layers, "w.hpp", **kwargs)

    def test_int4_conv_tracks_onnx_runtime(self):
        """Real int4 requantization of every weight layer: close to ONNX
        Runtime, further than int4 dense layers alone."""
        torch.manual_seed(0)
        tag = "cg_i4c"
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True, tag)
        layers = ti.parse_onnx_model(path)
        exe4, g4 = compile_model(layers, self.workdir, tag + "_4", int4_dense=True, int4_conv=True)
        ref4, got4 = run_both(path, layers, exe4, calibration_like=True)
        err4 = np.abs(ref4 - got4)
        corr = float(np.corrcoef(ref4.reshape(-1), got4.reshape(-1))[0, 1])
        print(f"\n  int4 everywhere: mean |ort - tinymind| {err4.mean():.2f} LSB, max {err4.max()} LSB, "
              f"correlation {corr:.4f}")
        self.assertGreater(corr, 0.95)

    def test_qat_int4_weights_survive_quantization_exactly(self):
        """tinymind_qat holds every Conv / Linear weight on its channel's int4
        grid. Exported, quantized to int8 by ONNX Runtime and requantized to
        int4 by the generator, those weights must come back exactly; the
        same model without QAT must not."""
        import copy
        import tinymind_qat
        torch.manual_seed(3)
        for k, (net, shape) in enumerate(((ConvNet(), INPUT_SHAPE), (ResNetish(False), GRAPH_INPUT_SHAPE))):
            qat = tinymind_qat.finalize_int4_qat(tinymind_qat.prepare_int4_qat(copy.deepcopy(net)))
            self.assertTrue(all(tinymind_qat.int4_grid_codes(m.weight) for m in tinymind_qat.int4_modules(qat)))
            for model, tag, on_grid in ((qat, f"qat_{k}", True), (net, f"noqat_{k}", False)):
                layers = ti.parse_onnx_model(export_and_quantize(model, shape, self.workdir, "QDQ", True, tag))
                moved = 0.0
                for l in layers:
                    if l.op_type not in ("Conv", "DepthwiseConv", "Dense"):
                        continue
                    q4 = cg.requantize_int4(l)
                    w8 = l.weight.astype(np.float64).reshape(l.weight.shape[0], -1)
                    s8 = np.array(l.weight_scales if l.per_channel else l.weight_scales * w8.shape[0])
                    w4 = q4.codes.astype(np.float64).reshape(w8.shape[0], -1)
                    s4 = np.array(q4.scales)
                    # The int4 value against the int8 value, in int4 steps.
                    moved = max(moved, float(np.max(np.abs(w4 * s4[:, None] - w8 * s8[:, None]) / s4[:, None])))
                if on_grid:
                    self.assertLess(moved, 0.03, tag)  # int8 rounding of an int4 code: at most 0.5 / 18.1 step
                else:
                    self.assertGreater(moved, 0.3, tag)

    def test_int4_dense_tracks_onnx_runtime(self):
        """The real int4 requantization changes the weights, so the model
        no longer matches ONNX Runtime exactly; it stays close."""
        torch.manual_seed(0)
        tag = "cg_i4"
        path = export_and_quantize(ConvNet(), INPUT_SHAPE, self.workdir, "QDQ", True, tag)
        layers = ti.parse_onnx_model(path)
        exe8, _ = compile_model(layers, self.workdir, tag + "_8")
        exe4, g4 = compile_model(layers, self.workdir, tag + "_4", int4_dense=True)
        self.assertEqual(len(g4.int4_layers), 2)
        ref8, got8 = run_both(path, layers, exe8, calibration_like=True)
        ref4, got4 = run_both(path, layers, exe4, calibration_like=True)
        err8 = np.abs(ref8 - got8)
        err4 = np.abs(ref4 - got4)
        corr = float(np.corrcoef(ref4.reshape(-1), got4.reshape(-1))[0, 1])
        print(f"\n  int4 dense: mean |ort - tinymind| {err4.mean():.2f} LSB (int8: {err8.mean():.2f}), "
              f"max {err4.max()} LSB, correlation {corr:.4f}")
        self.assertLessEqual(int(err8.max()), 1)
        self.assertGreater(corr, 0.98)
        self.assertLess(err4.mean(), 4.0)

    def check_16x8(self, net, shape, tag, fmt="QDQ", per_channel=True, seed=0, extra=()):
        """Generate the int8 and the 16x8 model from one quantized ONNX
        model and compare both with cg.float_reference(): the 16x8 model must
        track it far more closely. Returns (err8, err16) in output-range units."""
        torch.manual_seed(seed)
        path = export_and_quantize(net, shape, self.workdir, fmt, per_channel, tag)
        layers = ti.parse_onnx_model(path)
        exe8, g8 = compile_model(layers, self.workdir, tag + "_8")
        exe16, g16 = compile_model(layers, self.workdir, tag + "_16", activation_bits=16, extra=extra)
        self.assertIsNone(simulate_plan(layers, {j: 2 * v for j, v in g16.sizes.items()}, g16.plan, g16.overlap))
        self.assertEqual(g16.weight_bytes, g8.weight_bytes)
        first = next(l for l in layers if -1 in l.sources)
        last = layers[-1]
        gin = cg.int16_grid(first.input_scale, first.input_zp)
        if last.op_type == "Softmax":
            # Probabilities: 1/256 grid at 8 bits, 2^-15 at 16, out of 1.
            s16, s8, z8, span = cg.SOFTMAX16_OUTPUT_SCALE, cg.SOFTMAX_OUTPUT_SCALE, cg.SOFTMAX_OUTPUT_ZERO_POINT, 1.0
        else:
            s16 = cg.int16_grid(last.output_scale, last.output_zp).scale
            s8, z8, span = last.output_scale, last.output_zp, 255 * last.output_scale
        q8 = nhwc_inputs(shape, first)
        reals = [(q.reshape(-1) - first.input_zp) * first.input_scale for q in q8]
        q16 = [np.clip(np.rint(x / gin.scale), -32768, 32767).astype(np.int64) for x in reals]
        out8, = run_exes([exe8], q8)
        out16, = run_exes([exe16], q16)
        ref = np.array([cg.float_reference(layers, x) for x in reals])
        err8 = np.abs((out8 - z8) * s8 - ref) / span
        err16 = np.abs(out16 * s16 - ref) / span
        print(f"\n  16x8 {tag}: max |model - float| / output range: int8 {err8.max():.2e}, "
              f"16x8 {err16.max():.2e} (mean {err8.mean():.2e} / {err16.mean():.2e}); "
              f"arena {g8.plan.arena_size} -> {g16.plan.arena_size} B")
        self.assertGreater(len(np.unique(out16)), 4)
        self.assertEqual(g16.plan.arena_size, 2 * g8.plan.arena_size)
        return err8, err16

    def test_16x8_tracks_float_far_closer_than_int8(self):
        for net, shape, tag in ((ConvNet(), INPUT_SHAPE, "cg16_chain"),
                                (ResNetish(False), GRAPH_INPUT_SHAPE, "cg16_res"),
                                (ActNet(), (1, 6), "cg16_act")):
            err8, err16 = self.check_16x8(net, shape, tag)
            self.assertLess(err16.max(), 5e-4, tag)
            self.assertLess(40 * err16.mean(), err8.mean(), tag)
        # Per-tensor weights take QConv2D / QDense with a single requantizer.
        err8, err16 = self.check_16x8(ResNetish(False), GRAPH_INPUT_SHAPE, "cg16_res_pt", per_channel=False, seed=1)
        self.assertLess(40 * err16.mean(), err8.mean())

    def test_16x8_softmax_tracks_float(self):
        """A model ending in a softmax generates QSoftmaxInt16 (TFLite's int16
        softmax, bit-exact with TFLite in the quantization suite)."""
        err8, err16 = self.check_16x8(ResNetish(True), GRAPH_INPUT_SHAPE, "cg16_sm")
        self.assertLess(err16.max(), 2e-4)
        self.assertLess(40 * err16.mean(), err8.mean())

    def test_16x8_under_sanitizers(self):
        flags = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer")
        self.check_16x8(ResNetish(False), GRAPH_INPUT_SHAPE, "cg16_asan", extra=flags)

    def test_16x8_refusals(self):
        torch.manual_seed(0)
        path = export_and_quantize(ResNetish(True), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", True, "cg16_ref")
        layers = ti.parse_onnx_model(path)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "int4"):
                cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers[:-1], "w.hpp", activation_bits=16,
                                     int4_dense=True)
            with self.assertRaisesRegex(ValueError, "int4"):
                cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers[:-1], "w.hpp", activation_bits=16,
                                     int4_conv=True)
            with self.assertRaisesRegex(ValueError, "8 or 16"):
                cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers[:-1], "w.hpp", activation_bits=12)

    def test_softmax_feeding_a_layer_is_refused(self):
        layers = [_rec("Softmax", [-1], "sm"), _rec("Relu", [0], "r")]
        layers[0].geometry = {}
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "input|softmax"):
            cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers, "w.hpp")


TRAIN_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "qformat.hpp"
#include "@HEADER@"

namespace
{
    // The deltas' type as a double and back: float and double convert, a
    // QValue is its raw word over 2^F (rounded to nearest on the way in).
    template<typename T>
    double asDouble(const T& v)
    {
        return static_cast<double>(v);
    }

    template<unsigned I, unsigned F, bool S, template<typename, unsigned> class R, template<typename> class W>
    double asDouble(const tinymind::QValue<I, F, S, R, W>& v)
    {
        return static_cast<double>(v.getValue()) / static_cast<double>(1ULL << F);
    }

    template<typename T>
    struct FromDouble
    {
        static T get(const double v)
        {
            return static_cast<T>(v);
        }
    };

    template<unsigned I, unsigned F, bool S, template<typename, unsigned> class R, template<typename> class W>
    struct FromDouble<tinymind::QValue<I, F, S, R, W> >
    {
        static tinymind::QValue<I, F, S, R, W> get(const double v)
        {
            const double scaled = v * static_cast<double>(1ULL << F);
            const long long raw = static_cast<long long>(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
            return tinymind::QValue<I, F, S, R, W>(
                static_cast<typename tinymind::QValue<I, F, S, R, W>::FullWidthFieldType>(raw));
        }
    };

    struct PrintHook
    {
        void before(std::size_t) {}
        void after(std::size_t layer, const int8_t* out, std::size_t size)
        {
            if (out == nullptr)
            {
                return;
            }
            std::printf("act %u", static_cast<unsigned>(layer));
            for (std::size_t k = 0; k < size; ++k)
            {
                std::printf(" %d", static_cast<int>(out[k]));
            }
            std::printf("\n");
        }
    };
}

int main()
{
    namespace m = @NS@;
    static int8_t input[m::kModelInputSize];
    static int8_t output[m::kModelOutputSize];
    alignas(m::kModelArenaAlignment) static int8_t arena[m::kModelArenaSize > 0 ? m::kModelArenaSize : 1];
    static m::ModelTrainable params;
    static m::ModelTrainValue deltas[m::kModelDeltaSize];
    std::memset(arena, 0x5A, sizeof(arena));
    for (std::size_t i = 0; i < m::kModelInputSize; ++i)
    {
        int v;
        if (std::scanf("%d", &v) != 1) { return 2; }
        input[i] = static_cast<int8_t>(v);
    }
    unsigned label = 0;
    double rate = 0.0;
    int steps = 0;
    if (std::scanf("%u %lf %d", &label, &rate, &steps) != 3) { return 2; }
    m::initTrainable(params);
    for (int step = 0; step < steps; ++step)
    {
        PrintHook hook;
        const bool report = (step == steps - 1);
        if (report)
        {
            m::forward(params, input, output, arena, hook);
        }
        else
        {
            m::forward(params, input, output, arena);
        }
        if (@SOFTMAX@)
        {
            @CROSS_ENTROPY@
        }
        else
        {
            for (std::size_t k = 0; k < m::kModelLogitSize; ++k)
            {
                double v = 0.0;
                if (std::scanf("%lf", &v) != 1) { return 2; }
                deltas[k] = FromDouble<m::ModelTrainValue>::get(v);
            }
        }
        if (report)
        {
            std::printf("delta");
            for (std::size_t k = 0; k < m::kModelLogitSize; ++k)
            {
                std::printf(" %.17g", asDouble(deltas[k]));
            }
            std::printf("\n");
        }
        m::backward(params, input, output, arena, deltas, FromDouble<m::ModelTrainValue>::get(rate));
        if (report)
        {
@PRINT@
        }
    }
    m::forward(params, input, output, arena);
    std::printf("final");
    for (std::size_t k = 0; k < m::kModelOutputSize; ++k)
    {
        std::printf(" %d", static_cast<int>(output[k]));
    }
    std::printf("\n");
    return 0;
}
"""


def _train_print(layers, plan):
    out = []
    for i in sorted(plan.specs):
        nm = ti.sanitize(layers[i].name)
        out.append(f'            std::printf("bias {i}");\n'
                   f"            for (int v : params.{nm}_biases) {{ std::printf(\" %d\", v); }}\n"
                   f'            std::printf("\\n");\n')
        if plan.specs[i][1] is not None:
            out.append(f'            std::printf("weight {i}");\n'
                       f"            for (int8_t v : params.{nm}_weights) {{ std::printf(\" %d\", static_cast<int>(v)); }}\n"
                       f'            std::printf("\\n");\n')
    return "".join(out)


def _nchw(v, H, W, C):
    return v.reshape(1, H, W, C).permute(0, 3, 1, 2)


def _nhwc(t):
    return t.permute(0, 2, 3, 1).reshape(-1)


def train_reference(layers, plan, q_input, acts, deltas, rate):
    """The trained parameters after one SGD step, from PyTorch's autograd on
    the dequantized model, over every layer backward() runs: each tensor
    takes its int8 value from the C++
    forward pass (acts), and gradients pass a clamp only where its output is
    not on the clamp (the straight-through estimator qtrain.hpp uses).
    Returns ({layer: (biases, weights or None)}, near_tie)."""
    import torch.nn.functional as tf
    dt = torch.float64

    def real(j):
        if j < 0:
            reader = next(l for l in layers if -1 in l.sources)
            return torch.tensor(reader.input_scale * (q_input.astype(np.float64) - reader.input_zp), dtype=dt)
        return torch.tensor(layers[j].output_scale * (acts[j].astype(np.float64) - layers[j].output_zp), dtype=dt)

    def ste(i, z, mask=True):
        layer = layers[i]
        v = real(i)
        if not mask:
            return v + (z - z.detach())
        q = torch.tensor(acts[i])
        lo, hi = (layer.output_zp, 127) if layer.op_type == "Relu" else (layer.act_min, layer.act_max)
        m = ((q != lo) & (q != hi)).to(dt)
        return v + (z - z.detach()) * m

    leaves = {}
    tensors = {}
    for i in sorted(plan.path):
        layer = layers[i]
        g = layer.geometry
        # A tensor off the path is a constant at its int8 value.
        x = tensors[layer.sources[0]] if layer.sources[0] in tensors else real(layer.sources[0])
        if layer.op_type in ("Dense", "Conv", "DepthwiseConv", "AveragePool"):
            sw = np.array(layer.weight_scales, dtype=np.float64)
            channels = cg._train_channels(layer)
            if sw.size == 1:
                sw = np.full(channels, sw[0])
            wq = layer.weight.astype(np.float64).reshape(channels, -1)
            bq = (layer.bias.astype(np.float64) if layer.bias is not None else np.zeros(channels))
            w = torch.tensor(sw[:, None] * wq, dtype=dt, requires_grad=i in plan.specs)
            b = torch.tensor(layer.input_scale * sw * bq, dtype=dt, requires_grad=i in plan.specs)
            if i in plan.specs:
                leaves[i] = (w, b, sw)
            if layer.op_type == "Dense":
                z = w @ x + b
            else:
                H, W, C = g["InputHeight"], g["InputWidth"], g["InputChannels"]
                KH, KW = g["KernelHeight"], g["KernelWidth"]
                xp = tf.pad(_nchw(x, H, W, C), (g["PadLeft"], g["PadRight"], g["PadTop"], g["PadBottom"]))
                if layer.op_type == "Conv":
                    kern = w.reshape(channels, KH, KW, C).permute(0, 3, 1, 2)
                    z = _nhwc(tf.conv2d(xp, kern, b, stride=(g["StrideH"], g["StrideW"])))
                else:
                    kern = w.reshape(C, 1, KH, KW)
                    z = _nhwc(tf.conv2d(xp, kern, b, stride=(g["StrideH"], g["StrideW"]), groups=C))
            x = ste(i, z)
        elif layer.op_type == "Relu":
            x = ste(i, x)
        elif layer.op_type == "MaxPool":
            H, W, C = g["InputHeight"], g["InputWidth"], g["InputChannels"]
            pads = (g.get("PadLeft", 0), g.get("PadRight", 0), g.get("PadTop", 0), g.get("PadBottom", 0))
            xp = tf.pad(_nchw(x, H, W, C), pads, value=-1e9)
            z = _nhwc(tf.max_pool2d(xp, (g["KernelHeight"], g["KernelWidth"]), stride=(g["StrideH"], g["StrideW"])))
            x = ste(i, z, mask=False)
        elif layer.op_type == "Add":
            b_in = layer.sources[1]
            z = x + (tensors[b_in] if b_in in tensors else real(b_in))
            x = ste(i, z)
        else:
            H, W, C = g["InputHeight"], g["InputWidth"], g["InputChannels"]
            if layer.op_type == "Mean":
                z = _nchw(x, H, W, C).mean(dim=(2, 3)).reshape(-1)
            else:
                pads = (g.get("PadLeft", 0), g.get("PadRight", 0), g.get("PadTop", 0), g.get("PadBottom", 0))
                k, st = (g["KernelHeight"], g["KernelWidth"]), (g["StrideH"], g["StrideW"])
                ones = tf.pad(torch.ones(1, C, H, W, dtype=dt), pads)
                z = _nhwc(tf.avg_pool2d(tf.pad(_nchw(x, H, W, C), pads), k, st) / tf.avg_pool2d(ones, k, st))
            x = ste(i, z)
        tensors[i] = x
    loss = -(tensors[plan.logits] * torch.tensor(deltas, dtype=dt)).sum()
    loss.backward()
    expected = {}
    tie = False
    for i, (w, b, sw) in leaves.items():
        layer = layers[i]
        units_b = rate * (-b.grad.numpy()) / (layer.input_scale * sw)
        units_w = rate * (-w.grad.numpy()) / sw[:, None]
        tie = tie or near_half(units_b)
        bq = (layer.bias.astype(np.int64) if layer.bias is not None else np.zeros(sw.size, dtype=np.int64))
        new_b = bq + np.array([lround_ref(u) for u in units_b], dtype=np.int64)
        new_w = None
        what = plan.specs[i][1]
        if what is not None:
            rows = range(sw.size) if what == "all" else what
            new_w = layer.weight.astype(np.int64).reshape(sw.size, -1).copy()
            for o in rows:
                tie = tie or near_half(units_w[o])
                new_w[o] = np.clip(new_w[o] + np.array([lround_ref(u) for u in units_w[o]]), -127, 127)
            new_w = new_w.reshape(-1)
        expected[i] = (new_b, new_w)
    return expected, tie


def check_delta_plan(test, layers, sizes, train):
    """No two tensors' deltas share bytes while both are live. Lifetimes are
    re-derived here from the path: a tensor's deltas are live from the first
    of its readers to run (backward() runs the path in reverse) until the
    layer that wrote it has run; the logits' from before the first step."""
    step = {i: k for k, i in enumerate(train.path)}
    live = {}
    for j in train.delta_offsets:
        readers = [step[i] for i in train.path if j in layers[i].sources]
        live[j] = (-1 if j == train.logits else min(readers), step[j])
    test.assertEqual(train.delta_offsets[train.logits], 0)
    # No plan is smaller than the bytes live at the busiest step; a chain's
    # plan must reach it.
    bound = max(sum(sizes[j] for j in live if live[j][0] <= t <= live[j][1]) for t in range(-1, len(train.path)))
    test.assertGreaterEqual(train.delta_size, bound)
    if not any(layers[i].op_type == "Add" for i in train.path):
        test.assertEqual(train.delta_size, bound)
    for a in live:
        test.assertLessEqual(train.delta_offsets[a] + sizes[a], train.delta_size)
        for b in live:
            if a < b and live[a][0] <= live[b][1] and live[b][0] <= live[a][1]:
                lo_a, lo_b = train.delta_offsets[a], train.delta_offsets[b]
                test.assertTrue(lo_a + sizes[a] <= lo_b or lo_b + sizes[b] <= lo_a,
                                f"deltas of {layers[a].name} and {layers[b].name} overlap while both are live")


def near_half(units):
    a = np.abs(np.asarray(units, dtype=np.float64))
    return bool(np.any(np.abs(a - np.floor(a) - 0.5) < 1e-7))


if HAVE_STACK:
    class ChainNet(nn.Module):
        """Conv 3x3 + ReLU -> MaxPool 2x2 -> depthwise 3x3 + ReLU -> pointwise
        + ReLU -> AvgPool 2x2 -> global average pool -> Linear [-> Softmax]:
        every layer kind backward() passes deltas through, in one chain."""

        def __init__(self, softmax, variant=False):
            super().__init__()
            self.softmax = softmax
            self.variant = variant
            self.c1 = nn.Conv2d(2, 6, 3, padding=1)
            self.dw = nn.Conv2d(6, 6, 3, padding=1, groups=6)
            self.pw = nn.Conv2d(6, 8, 1)
            self.f = nn.Linear(8, 5)

        def forward(self, x):
            if self.variant:
                h = torch.nn.functional.max_pool2d(torch.relu(self.c1(x)), 3, 2, 1)
            else:
                h = torch.nn.functional.max_pool2d(torch.relu(self.c1(x)), 2)
            h = torch.relu(self.dw(h))
            h = torch.relu(self.pw(h))
            h = torch.nn.functional.avg_pool2d(h, 2)
            h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
            h = self.f(h)
            return torch.softmax(h, 1) if self.softmax else h

    CHAIN_INPUT_SHAPE = (1, 2, 8, 12)


@unittest.skipUnless(HAVE_STACK, "needs torch, onnx and onnxruntime")
@unittest.skipIf(GXX is None, "needs g++")
class TrainableModels(unittest.TestCase):
    """trainable=: one SGD step of the generated backward() must give the
    parameters PyTorch's autograd gives on the dequantized chain, and
    forward() must compute what the inference-only model computes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def spec(self, layers):
        out = {}
        for layer in layers:
            if layer.op_type == "Dense":
                out[layer.name] = "weights"
            elif layer.op_type == "Conv" and layer.geometry["KernelHeight"] == 1:
                out[layer.name] = [1, 4, 6]
            elif layer.op_type in ("Conv", "DepthwiseConv"):
                out[layer.name] = "bias"
        return out

    def build(self, layers, tag, spec, extra=(), value_type="double"):
        weights = os.path.join(self.workdir, f"{tag}_weights.hpp")
        model = os.path.join(self.workdir, f"{tag}_model.hpp")
        ti.emit_weights_header(weights, tag, layers)
        gen = cg.emit_model_header(model, tag, layers, os.path.basename(weights), trainable=spec,
                                   train_value_type=value_type)
        softmax = layers[-1].op_type == "Softmax"
        src = (TRAIN_DRIVER.replace("@HEADER@", os.path.basename(model)).replace("@NS@", tag)
               .replace("@SOFTMAX@", "true" if softmax else "false")
               .replace("@CROSS_ENTROPY@", "m::crossEntropyDeltas(output, label, deltas);" if softmax else "")
               .replace("@PRINT@", _train_print(layers, gen.train)))
        exe = _compile(src, self.workdir, f"{tag}_train",
                       ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=0"]
                       + list(extra))
        return exe, gen

    def run_train(self, exe, q, label, rate, steps, logit_deltas=None):
        stdin = "\n".join(str(v) for v in q.reshape(-1).tolist()) + f"\n{label} {rate!r} {steps}\n"
        if logit_deltas is not None:
            stdin += " ".join(repr(float(v)) for v in logit_deltas) * 1 + "\n"
            stdin += ("\n" + " ".join(repr(float(v)) for v in logit_deltas)) * (steps - 1) + "\n"
        out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        acts, params, deltas, final = {}, {}, None, None
        for line in out.splitlines():
            head, *vals = line.split()
            if head == "act":
                acts[int(vals[0])] = np.array([int(v) for v in vals[1:]])
            elif head == "delta":
                deltas = np.array([float(v) for v in vals])
            elif head in ("bias", "weight"):
                params.setdefault(int(vals[0]), {})[head] = np.array([int(v) for v in vals[1:]])
            elif head == "final":
                final = np.array([int(v) for v in vals])
        return acts, params, deltas, final

    def check_chain(self, per_channel, softmax):
        torch.manual_seed(3)
        tag = f"trn_{int(per_channel)}_{int(softmax)}"
        path = export_and_quantize(ChainNet(softmax), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", per_channel, tag)
        layers = ti.parse_onnx_model(path)
        self.check_layers(layers, tag, self.spec(layers), CHAIN_INPUT_SHAPE,
                          f"chain per_channel={per_channel!s:5s} softmax={softmax!s:5s}")

    def check_layers(self, layers, tag, spec, input_shape, label_text):
        softmax = layers[-1].op_type == "Softmax"
        per_channel = True
        exe, gen = self.build(layers, tag, spec)
        # Every tensor backward() reads stays live to the end of the model, so
        # no later layer reuses its bytes.
        end = len(layers) - 1
        for j in gen.train.keep:
            if j < end:
                owner = next(b for b in gen.plan.buffers if j in b.layers)
                self.assertEqual(owner.last, end, f"{layers[j].name}: kept tensor dies before backward()")
        self.assertIn(layers[gen.train.first].sources[0], set(gen.train.keep) | {-1})
        check_delta_plan(self, layers, gen.sizes, gen.train)
        self.assertIsNone(simulate_plan(layers, gen.sizes, gen.plan, gen.overlap))
        plain, _ = compile_model(layers, self.workdir, tag + "_plain")
        inputs = nhwc_inputs(input_shape, layers[0], n=6, seed=11)
        classes = gen.sizes[len(layers) - 1]
        rng = np.random.default_rng(5)
        checked = changed = 0
        for n, q in enumerate(inputs):
            label = n % classes
            logit_deltas = None if softmax else rng.standard_normal(gen.sizes[gen.train.logits]) * 0.3
            rate = 0.05
            for _ in range(8):
                acts, params, deltas, _ = self.run_train(exe, q, label, rate, 1, logit_deltas)
                want, tie = train_reference(layers, gen.train, q.reshape(-1), acts, deltas, rate)
                if not tie:
                    break
                rate *= 1.000137
            self.assertFalse(tie, "no learning rate away from a rounding tie")
            # forward() over the trainable params is the inference-only model.
            (plain_out,) = run_exes([plain], [q])
            np.testing.assert_array_equal(acts[len(layers) - 1], plain_out[0])
            for i, (new_b, new_w) in want.items():
                np.testing.assert_array_equal(params[i]["bias"], new_b, err_msg=f"{layers[i].name} biases")
                old_b = layers[i].bias if layers[i].bias is not None else np.zeros_like(new_b)
                changed += int(np.sum(new_b != old_b))
                if new_w is not None:
                    np.testing.assert_array_equal(params[i]["weight"], new_w, err_msg=f"{layers[i].name} weights")
                    changed += int(np.sum(new_w != layers[i].weight.reshape(-1)))
                checked += 1
        self.assertGreater(changed, 20, "the step must move parameters, or the comparison is empty")
        # A second step starts from the first step's parameters: forward()
        # must run on them (the inference-only model built from updated
        # records computes the same) and backward() must pass deltas through
        # them, not through the shipped weights.
        q = inputs[0]
        logit_deltas = None if softmax else rng.standard_normal(gen.sizes[gen.train.logits]) * 0.3
        rate = 0.05
        for _ in range(8):
            _, first, _, _ = self.run_train(exe, q, 0, rate, 1, logit_deltas)
            updated = copy.deepcopy(layers)
            for i, got in first.items():
                updated[i].bias = got["bias"].astype(np.int32)
                if "weight" in got:
                    updated[i].weight = got["weight"].astype(np.int8).reshape(updated[i].weight.shape)
            acts, params, deltas, _ = self.run_train(exe, q, 0, rate, 2, logit_deltas)
            want, tie = train_reference(updated, gen.train, q.reshape(-1), acts, deltas, rate)
            if not tie:
                break
            rate *= 1.000137
        self.assertFalse(tie)
        plain2, _ = compile_model(updated, self.workdir, tag + "_plain2")
        (plain2_out,) = run_exes([plain2], [q])
        np.testing.assert_array_equal(acts[len(layers) - 1], plain2_out[0])
        for i, (new_b, new_w) in want.items():
            np.testing.assert_array_equal(params[i]["bias"], new_b, err_msg=f"{layers[i].name} biases, step 2")
            if new_w is not None:
                np.testing.assert_array_equal(params[i]["weight"], new_w, err_msg=f"{layers[i].name} weights, step 2")
        # Training on one sample moves its output toward the target.
        q, label = inputs[0], 2
        logit_deltas = None
        before = after = None
        if softmax:
            acts, _, _, _ = self.run_train(exe, q, label, 0.05, 1)
            before = acts[len(layers) - 1]
            _, _, _, after = self.run_train(exe, q, label, 0.05, 30)
            self.assertGreater(after[label], before[label] + 10)
        del per_channel
        print(f"\n  trainable {label_text}: {checked} layer steps "
              f"equal autograd's, {changed} parameters moved; arena {gen.plan.arena_size} B, "
              f"deltas {gen.train.delta_size} values"
              + (f"; 30 steps: p[{label}] {before[label]} -> {after[label]}" if softmax else ""))

    def test_chain_per_channel_softmax(self):
        self.check_chain(True, True)

    def test_chain_per_tensor_logits(self):
        self.check_chain(False, False)

    def test_relu_padded_max_pool_and_avg_pool(self):
        # A padded max pool, then two records ONNX Runtime does not produce
        # here: a standalone Relu after the pool (a no-op on its non-negative
        # values, but its own record with its own mask), and the average pool
        # before the global one as a TFLite-style AvgPool2D record
        # (QAvgPool2D, on its input's grid).
        torch.manual_seed(3)
        tag = "trn_variant"
        path = export_and_quantize(ChainNet(True, variant=True), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", True, tag)
        layers = ti.parse_onnx_model(path)
        m = next(i for i, l in enumerate(layers) if l.op_type == "MaxPool")
        self.assertEqual(layers[m].geometry.get("PadTop"), 1)
        relu = copy.deepcopy(layers[m])
        relu.op_type, relu.name, relu.sources, relu.geometry = "Relu", "pool_relu", [m], {}
        relu.input_scale, relu.input_zp = relu.output_scale, relu.output_zp
        for later in layers[m + 1:]:
            later.sources = [j + 1 if j >= m else j for j in later.sources]
        layers.insert(m + 1, relu)
        ops = [l.op_type for l in layers]
        k = ops.index("AveragePool")
        avg = layers[k]
        avg.op_type, avg.weight, avg.bias = "AvgPool2D", None, None
        avg.output_scale, avg.output_zp, avg.act_min, avg.act_max = avg.input_scale, avg.input_zp, -128, 127
        layers[k + 1].input_scale, layers[k + 1].input_zp = avg.input_scale, avg.input_zp
        self.check_layers(layers, tag, self.spec(layers), CHAIN_INPUT_SHAPE,
                          "chain with a ReLU, a padded max pool and an AvgPool2D")

    def test_tflite_digits_mean(self):
        # The committed TFLite digits model ends in Conv -> MEAN -> Dense ->
        # Softmax after its residual Add (its parser needs only numpy).
        sys.path.insert(0, os.path.join(HERE, "..", "import_tflite"))
        import tinymind_import_tflite as tt
        model = os.path.join(HERE, "..", "..", "examples", "tflite_digits_int8", "models", "digits_int8.tflite")
        layers = tt.parse_tflite_model(model)
        ops = [l.op_type for l in layers]
        self.assertEqual(ops[-4:], ["Conv", "Mean", "Dense", "Softmax"])
        spec = {layers[-4].name: [0, 2], layers[-2].name: "weights"}
        shape = (1,) + tuple(layers[0].geometry[k] for k in ("InputChannels", "InputHeight", "InputWidth"))
        self.check_layers(layers, "trn_tflite", spec, shape, "TFLite digits (Conv, MEAN, Dense)")

    def test_residual_add(self):
        # The residual block's input (the max pool) feeds both the depthwise
        # branch and the Add, so its deltas are the sum of two paths, and
        # the first convolution trains through both.
        torch.manual_seed(1)
        path = export_and_quantize(ResNetish(True), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", True, "trn_res_add")
        layers = ti.parse_onnx_model(path)
        ops = [l.op_type for l in layers]
        self.assertIn("Add", ops)
        spec = {layers[0].name: "bias",
                next(l.name for l in layers if l.op_type == "DepthwiseConv"): "weights",
                next(l.name for l in layers if l.op_type == "Conv" and l.geometry["KernelHeight"] == 1): [0, 3],
                next(l.name for l in layers if l.op_type == "Dense"): "weights"}
        self.check_layers(layers, "trn_res_add", spec, GRAPH_INPUT_SHAPE, "residual (Add, a tensor read twice)")

    def test_digits_residual(self):
        # The committed digits model: c1 feeds c2 and the Add around it.
        model = os.path.join(HERE, "..", "..", "examples", "onnx_digits_int8", "models", "digits_int8.onnx")
        layers = ti.parse_onnx_model(model)
        spec = {"c1_Conv": "bias", "c2_Conv": [1, 5], "dw_Conv": "bias", "fc_Gemm": "weights"}
        self.check_layers(layers, "trn_digits_res", spec, (1, 1, 8, 8), "digits through its residual Add")

    def test_delta_plan_is_tight(self):
        # On the digits model's last block, greedy-by-size from the bottom
        # needs 394 values (the pointwise layer's 256 land above the
        # logits' 10); its deltas belong at the top, opposite the depthwise
        # layer's, which reaches the busiest step's 384.
        model = os.path.join(HERE, "..", "..", "examples", "onnx_digits_int8", "models", "digits_int8.onnx")
        layers = ti.parse_onnx_model(model)
        with tempfile.TemporaryDirectory() as d:
            for spec in ({"dw_Conv": "bias", "pw_Conv": "bias", "fc_Gemm": "bias"},
                         {"c1_Conv": "bias", "c2_Conv": "bias", "fc_Gemm": "weights"}):
                ti.emit_weights_header(os.path.join(d, "w.hpp"), "m", layers)
                gen = cg.emit_model_header(os.path.join(d, "m.hpp"), "m", layers, "w.hpp", trainable=spec)
                check_delta_plan(self, layers, gen.sizes, gen.train)
                if "dw_Conv" in spec:
                    self.assertEqual(gen.train.delta_size, 384)

    def check_fixed_point(self, layers, tag, spec, input_shape):
        """A q12.20 model's step against autograd's on the same int8 forward
        pass and the same deltas: only the fixed-point rounding of the deltas
        differs: a delta scaled by a weight scale near 0.002 keeps a few dozen
        raw steps, so deep in the chain a step can be a few percent off.
        Each parameter must land within 2 units plus 5% of its step (a wrong
        scale or an overflow misses by far more)."""
        exe, gen = self.build(layers, tag, spec, value_type="q12.20")
        with open(os.path.join(self.workdir, f"{tag}_model.hpp")) as f:
            text = f.read()
        self.assertIn("typedef tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy> ModelTrainValue;", text)
        self.assertNotIn("float", text.split("namespace model_detail")[1].split("struct ModelTrainable")[0])
        inputs = nhwc_inputs(input_shape, layers[0], n=6, seed=11)
        classes = gen.sizes[len(layers) - 1]
        compared = off_by_one = moved = 0
        worst = 0.0
        for n, q in enumerate(inputs):
            acts, params, deltas, _ = self.run_train(exe, q, n % classes, 0.05, 1)
            want, _ = train_reference(layers, gen.train, q.reshape(-1), acts, deltas, 0.05)
            for i, (new_b, new_w) in want.items():
                pairs = [(params[i]["bias"], new_b, layers[i].bias)]
                if new_w is not None:
                    pairs.append((params[i]["weight"], new_w, layers[i].weight.reshape(-1)))
                for got, exp, old in pairs:
                    base = (old if old is not None else np.zeros_like(exp)).astype(np.int64)
                    diff = np.abs(got.astype(np.int64) - exp.astype(np.int64))
                    allowed = 2 + 0.05 * np.abs(exp.astype(np.int64) - base)
                    compared += diff.size
                    off_by_one += int(np.sum(diff > 0))
                    worst = max(worst, float(np.max(diff / allowed)))
                    moved += int(np.sum(exp != base))
        self.assertLessEqual(worst, 1.0)
        self.assertLess(off_by_one, 0.5 * moved)
        self.assertGreater(moved, 20)
        _, _, _, after = self.run_train(exe, inputs[0], 2, 0.05, 30)
        acts, _, _, _ = self.run_train(exe, inputs[0], 2, 0.05, 1)
        if layers[-1].op_type == "Softmax":
            self.assertGreater(after[2], acts[len(layers) - 1][2] + 10)
        # The model needs no floating point: it builds freestanding.
        src = (f'#include <cstdint>\n#include "{tag}_model.hpp"\n'
               f"namespace m = {tag};\n"
               "int8_t in[m::kModelInputSize], out[m::kModelOutputSize];\n"
               "alignas(m::kModelArenaAlignment) int8_t arena[m::kModelArenaSize];\n"
               "m::ModelTrainable params;\nm::ModelTrainValue d[m::kModelDeltaSize];\n"
               "int main()\n{\n    m::initTrainable(params);\n    m::forward(params, in, out, arena);\n"
               "    m::crossEntropyDeltas(out, 1, d);\n"
               "    m::backward(params, in, out, arena, d, m::ModelTrainValue(static_cast<m::ModelTrainValue::FullWidthFieldType>(52429)));\n"
               "    return out[0];\n}\n")
        _compile(src, self.workdir, f"{tag}_freestanding",
                 ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"])
        print(f"\n  q12.20 deltas, {tag}: {compared} parameters compared, {moved} moved, {off_by_one} off "
              f"autograd's (worst {worst:.2f} of the allowance); 30 steps: p[2] {acts[len(layers) - 1][2]} -> {after[2]}; "
              "builds freestanding")

    def test_fixed_point_deltas(self):
        torch.manual_seed(3)
        path = export_and_quantize(ChainNet(True), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", True, "trn_q")
        layers = ti.parse_onnx_model(path)
        self.check_fixed_point(layers, "trn_q", self.spec(layers), CHAIN_INPUT_SHAPE)
        sys.path.insert(0, os.path.join(HERE, "..", "import_tflite"))
        import tinymind_import_tflite as tt
        model = os.path.join(HERE, "..", "..", "examples", "tflite_digits_int8", "models", "digits_int8.tflite")
        tfl = tt.parse_tflite_model(model)
        shape = (1,) + tuple(tfl[0].geometry[k] for k in ("InputChannels", "InputHeight", "InputWidth"))
        self.check_fixed_point(tfl, "trn_q_tflite", {tfl[-4].name: [0, 2], tfl[-2].name: "weights"}, shape)

    def test_fixed_point_format_checks(self):
        torch.manual_seed(3)
        path = export_and_quantize(ChainNet(True), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", True, "trn_qf")
        layers = ti.parse_onnx_model(path)
        dense = next(l.name for l in layers if l.op_type == "Dense")
        with tempfile.TemporaryDirectory() as d:
            def gen(vt):
                cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers, "w.hpp", trainable={dense: "weights"},
                                     train_value_type=vt)
            gen("q12.20")
            with self.assertRaisesRegex(ValueError, "fractional bits"):
                gen("q16.16")
            with self.assertRaisesRegex(ValueError, "integer bits"):
                gen("q2.30")
            with self.assertRaisesRegex(ValueError, "16 or 32 bits"):
                gen("q10.10")
            with self.assertRaisesRegex(ValueError, "qI.F"):
                gen("fixed")

    def test_refusals(self):
        torch.manual_seed(0)
        path = export_and_quantize(ResNetish(True), GRAPH_INPUT_SHAPE, self.workdir, "QDQ", True, "trn_res")
        res = ti.parse_onnx_model(path)
        path = export_and_quantize(ChainNet(True), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", True, "trn_ref")
        chain = ti.parse_onnx_model(path)
        dense = next(l.name for l in chain if l.op_type == "Dense")
        with tempfile.TemporaryDirectory() as d:
            def gen(layers, **kw):
                cg.emit_model_header(os.path.join(d, "m.hpp"), "net", layers, "w.hpp", **kw)
            branched = copy.deepcopy(chain)
            pw = next(i for i, l in enumerate(branched) if l.op_type == "Conv" and l.geometry["KernelHeight"] == 1)
            branched[pw].sources = [pw - 2]
            with self.assertRaisesRegex(ValueError, "does not feed the logits"):
                gen(branched, trainable={branched[pw - 1].name: "bias"})
            add = next(i for i, l in enumerate(res) if l.op_type == "Add")
            constant = copy.deepcopy(res)
            constant[add].weight = np.zeros(4, dtype=np.int8)
            with self.assertRaisesRegex(ValueError, "constant operand"):
                gen(constant, trainable={res[0].name: "bias"})
            with self.assertRaisesRegex(ValueError, "no layer named"):
                gen(chain, trainable={"nope": "bias"})
            with self.assertRaisesRegex(ValueError, "channels must be in"):
                gen(chain, trainable={dense: [9]})
            with self.assertRaisesRegex(ValueError, "bias"):
                gen(chain, trainable={dense: "everything"})
            with self.assertRaisesRegex(ValueError, "only dense"):
                gen(chain, trainable={next(l.name for l in chain if l.op_type == "MaxPool"): "bias"})
            with self.assertRaisesRegex(ValueError, "excludes"):
                gen(chain, trainable={dense: "bias"}, int4_dense=True)
            with self.assertRaisesRegex(ValueError, "train_value_type"):
                gen(chain, trainable={dense: "bias"}, train_value_type="half")
            with self.assertRaisesRegex(ValueError, "names no layer"):
                gen(chain, trainable={})
        torch.manual_seed(0)
        path = export_and_quantize(ActNet(), (1, 6), self.workdir, "QDQ", True, "trn_act")
        act = ti.parse_onnx_model(path)
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "cannot pass deltas"):
            cg.emit_model_header(os.path.join(d, "m.hpp"), "net", act, "w.hpp",
                                 trainable={act[0].name: "bias"})


def lround_ref(x):
    return int(np.floor(x + 0.5)) if x >= 0 else int(np.ceil(x - 0.5))



ADAPT_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

typedef @NS@::ModelActivationType T;
static T input[@NS@::kModelInputSize];
static T output[@NS@::kModelOutputSize];
alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize / sizeof(T) : 1];
static @NS@::ModelCalibration calib;
static @NS@::ModelAdaptationTargets targets;
static @NS@::ModelAdaptation adapt;

static bool readFrame()
{
    for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
    {
        int v;
        if (std::scanf("%d", &v) != 1) { return false; }
        input[i] = static_cast<T>(v);
    }
    return true;
}

static void print(const char* tag)
{
    std::printf("%s", tag);
    for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i) { std::printf(" %d", static_cast<int>(output[i])); }
    std::printf("\n");
}

// stdin: calibration frame count, momentum shift, then the calibration
// frames, then any number of stream frames. Prints "cal" (calibrate()) and
// "fwd" (forward()) for each calibration frame, and "plain" (forward()),
// "frozen" (forwardAdapted() without observing) and "adapted"
// (forwardAdapted()) for each stream frame.
int main()
{
    int calibrationFrames = 0;
    unsigned shift = 0;
    if (std::scanf("%d %u", &calibrationFrames, &shift) != 2) { return 2; }
    std::memset(arena, 0x5A, sizeof(arena));
    @NS@::resetCalibration(calib);
    for (int f = 0; f < calibrationFrames; ++f)
    {
        if (!readFrame()) { return 2; }
        @NS@::calibrate(calib, input, output, arena);
        print("cal");
        @NS@::forward(input, output, arena);
        print("fwd");
    }
    @NS@::calibrationTargets(calib, targets);
    @NS@::initAdaptation(adapt, targets, shift);
    while (readFrame())
    {
        @NS@::forward(input, output, arena);
        print("plain");
        @NS@::forwardAdapted(adapt, input, output, arena, false);
        print("frozen");
        @NS@::forwardAdapted(adapt, input, output, arena);
        print("adapted");
    }
    return 0;
}
"""


@unittest.skipUnless(HAVE_STACK, "needs torch, onnx and onnxruntime")
@unittest.skipIf(GXX is None, "needs g++")
class AdaptiveModels(unittest.TestCase):
    """adapt=: the generated calibrate(), initAdaptation() and
    forwardAdapted() (cpp/qtta.hpp). forward() and calibrate() compute what
    the model without adapt= computes, an unshifted frame adapted against
    its own statistics comes out unchanged, and on a drifting input the
    adapted model stays much closer to the clean outputs than the shipped
    one."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build(self, layers, tag, adapt, step=1):
        weights = os.path.join(self.workdir, f"{tag}_weights.hpp")
        model = os.path.join(self.workdir, f"{tag}_model.hpp")
        ti.emit_weights_header(weights, tag, layers)
        gen = cg.emit_model_header(model, tag, layers, os.path.basename(weights), adapt=adapt,
                                   adapt_pixel_step=step)
        src = ADAPT_DRIVER.replace("@HEADER@", os.path.basename(model)).replace("@NS@", tag)
        exe = _compile(src, self.workdir, f"{tag}_adapt",
                       ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"])
        return exe, gen

    def run_adapt(self, exe, calibration, stream, shift):
        frames = list(calibration) + list(stream)
        stdin = f"{len(calibration)} {shift}\n" + "".join(
            "\n".join(str(v) for v in q.reshape(-1).tolist()) + "\n" for q in frames)
        out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        rows = {}
        for line in out.splitlines():
            head, *vals = line.split()
            rows.setdefault(head, []).append([int(v) for v in vals])
        return {k: np.array(v) for k, v in rows.items()}

    def chain(self, per_channel, tag):
        torch.manual_seed(3)
        path = export_and_quantize(ChainNet(False), CHAIN_INPUT_SHAPE, self.workdir, "QDQ", per_channel, tag)
        layers = ti.parse_onnx_model(path)
        adapt = [l.name for l in layers if l.op_type in ("Conv", "DepthwiseConv")]
        self.assertEqual(len(adapt), 3)
        return layers, adapt

    @staticmethod
    def gaussian_frames(layer, n, seed, gain=1.0, offset=0.0):
        """Frames of 0.5 sigma noise, and the same frames as x' = gain x + offset,
        on the model's input grid."""
        rng = np.random.default_rng(seed)
        s, zp = layer.input_scale, layer.input_zp
        clean, drift = [], []
        for _ in range(n):
            x = 0.5 * rng.standard_normal(CHAIN_INPUT_SHAPE)
            for target, v in ((clean, x), (drift, gain * x + offset)):
                q = np.clip(np.rint(v / s) + zp, -128, 127).astype(np.int64)
                target.append(np.transpose(q, (0, 2, 3, 1)))
        return clean, drift

    def test_forward_and_calibrate_are_unchanged(self):
        for per_channel in (True, False):
            with self.subTest(per_channel=per_channel):
                layers, adapt = self.chain(per_channel, f"adp_same_{int(per_channel)}")
                exe, gen = self.build(layers, f"adp_same_{int(per_channel)}", adapt)
                self.assertEqual(gen.adapted, sorted(i for i, l in enumerate(layers) if l.name in adapt))
                plain, _ = compile_model(layers, self.workdir, f"adp_plain_{int(per_channel)}")
                frames = nhwc_inputs(CHAIN_INPUT_SHAPE, layers[0], n=6, seed=13)
                rows = self.run_adapt(exe, frames, frames, 5)
                want = run_exes([plain], frames)[0]
                np.testing.assert_array_equal(rows["cal"], want)
                np.testing.assert_array_equal(rows["fwd"], want)
                np.testing.assert_array_equal(rows["plain"], want)

    def test_unshifted_frame_is_unchanged(self):
        """Targets from one frame, then that frame adapted with momentum 1:
        the running statistics equal the targets, so a = 1, the bias moves by
        nothing, and forwardAdapted() is forward()."""
        for per_channel in (True, False):
            with self.subTest(per_channel=per_channel):
                layers, adapt = self.chain(per_channel, f"adp_id_{int(per_channel)}")
                for step in (1, 2):
                    exe, _ = self.build(layers, f"adp_id_{int(per_channel)}_{step}", adapt, step)
                    for frame in nhwc_inputs(CHAIN_INPUT_SHAPE, layers[0], n=4, seed=17):
                        rows = self.run_adapt(exe, [frame], [frame], 0)
                        np.testing.assert_array_equal(rows["adapted"], rows["plain"])

    def test_drift_is_recalibrated(self):
        """Calibrated on 48 clean frames; then 150 frames under a gain of 0.6
        and an offset of 0.25 on the input, adapted with momentum 2^-3. Over
        the last 50, the adapted model's logits stay far closer to the clean
        frames' logits than the shipped model's do, also when a frame runs
        on the adapted parameters without being observed."""
        for per_channel in (True, False):
            with self.subTest(per_channel=per_channel):
                layers, adapt = self.chain(per_channel, f"adp_drift_{int(per_channel)}")
                exe, _ = self.build(layers, f"adp_drift_{int(per_channel)}", adapt, 1)
                calibration, _ = self.gaussian_frames(layers[0], 48, 21)
                clean, drift = self.gaussian_frames(layers[0], 150, 22, gain=0.6, offset=0.25)
                want = self.run_adapt(exe, [], clean, 3)["plain"]
                rows = self.run_adapt(exe, calibration, drift, 3)
                shipped = float(np.abs(rows["plain"][100:] - want[100:]).mean())
                adapted = float(np.abs(rows["adapted"][100:] - want[100:]).mean())
                frozen = float(np.abs(rows["frozen"][100:] - want[100:]).mean())
                # Without observing, a frame runs on the parameters as the last
                # observed frame left them: the shipped ones before any, and
                # adapted ones (one frame behind) after.
                np.testing.assert_array_equal(rows["frozen"][0], rows["plain"][0])
                self.assertLess(frozen, 0.5 * shipped)
                print(f"\n  drift per_channel={per_channel!s:5s}: mean |logit error| shipped {shipped:.2f}, "
                      f"adapted {adapted:.2f}")
                self.assertGreater(shipped, 2.0)
                self.assertLess(adapted, 0.5 * shipped)

    def test_refusals(self):
        layers, adapt = self.chain(True, "adp_ref")
        out = os.path.join(self.workdir, "adp_ref_model.hpp")
        dense = next(l.name for l in layers if l.op_type == "Dense")
        with self.assertRaisesRegex(ValueError, "only convolutions and depthwise convolutions adapt"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=[dense])
        with self.assertRaisesRegex(ValueError, "no layer named"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=["nope"])
        with self.assertRaisesRegex(ValueError, "names no layer"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=[])
        with self.assertRaisesRegex(ValueError, "excludes activation_bits=16"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=adapt, weights_blob=True)
        with self.assertRaisesRegex(ValueError, "at least two sampled output pixels"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=adapt, adapt_pixel_step=1000)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            cg.emit_model_header(out, "r", layers, "w.hpp", adapt=adapt, adapt_pixel_step=0)


if __name__ == "__main__":
    unittest.main()
