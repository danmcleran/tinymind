#!/usr/bin/env python3
"""Copyright (c) 2027 Dan McLeran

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

Random PyTorch models through the ONNX importer, compared with ONNX Runtime.

For each seed: build a small random model, export and quantize it, import it,
compile the generated header and compare its outputs with ONNX Runtime's on
the output's int8 grid. ONNX Runtime computes some layers in float between two
quantized ones, so outputs may be a step apart, and later layers can add to
that: a model fails when the outputs are on average more than MEAN_LIMIT steps
apart or one is more than MAX_LIMIT. A wrong order, size or constant gives far
larger differences. A model the importer refuses passes, and the refusals are
counted.

    .venv/bin/python random_models.py --seed 1 --count 200 --jobs 4

Exits with 1 if a model differs, does not compile or crashes the importer. Run
one seed again with --count 1; --keep DIR keeps its generated files.
"""

import os
import subprocess
import sys

MEAN_LIMIT, MAX_LIMIT = 2.5, 20


def network(torch, rng, shape):
    """A random torch.nn.Module for an input of this shape. Each step reads
    an earlier tensor, or two; a step that does not fit the shapes is left
    out."""
    nn, F = torch.nn, torch.nn.functional

    def rand(lo, hi):
        return int(rng.integers(lo, hi))

    def chance(p):
        return bool(rng.random() < p)

    activations = {"none": lambda v: v, "relu": F.relu, "relu6": F.relu6, "sigmoid": torch.sigmoid,
                   "tanh": torch.tanh, "hardswish": F.hardswish, "leaky": lambda v: F.leaky_relu(v, 0.1), "elu": F.elu}

    def step(op, c, h, w):
        """(module or None, function of (module, x, other))."""
        kernel = rand(1, min(h, 5) + 1), rand(1, min(w, 5) + 1)
        stride = (1, 1) if chance(0.5) else (rand(1, 4), rand(1, 4))
        pad = rand(0, kernel[0] // 2 + 1), rand(0, kernel[1] // 2 + 1)
        act = activations[str(rng.choice(list(activations), p=[.25, .35, .1, .05, .05, .05, .1, .05]))]
        if op in ("conv", "bnconv"):
            out, dilation = rand(1, 9), (1, 1) if chance(0.8) else (2, 1)
            m = nn.Conv2d(c, out, kernel, stride, pad, dilation=dilation, bias=chance(0.8))
            return nn.Sequential(m, nn.BatchNorm2d(out)) if op == "bnconv" else m, lambda m, x, y: act(m(x))
        if op == "dw":
            return nn.Conv2d(c, c * int(rng.choice([1, 1, 2])), kernel, stride, pad, groups=c), \
                lambda m, x, y: act(m(x))
        if op == "group" and c % 2 == 0:
            return nn.Conv2d(c, 2 * rand(1, 4), kernel, stride, pad, groups=2), lambda m, x, y: act(m(x))
        if op == "tconv":
            return nn.ConvTranspose2d(c, rand(1, 5), kernel, stride, pad), lambda m, x, y: act(m(x))
        if op == "maxpool":
            return nn.MaxPool2d(kernel, stride, pad, ceil_mode=chance(0.2)), lambda m, x, y: m(x)
        if op == "avgpool":
            return nn.AvgPool2d(kernel, stride, pad, count_include_pad=chance(0.5)), lambda m, x, y: m(x)
        if op == "prelu":
            return nn.PReLU(c), lambda m, x, y: m(x)
        if op == "gate":
            mean = (lambda x: x.mean((2, 3), keepdim=True)) if chance(0.5) else (lambda x: F.adaptive_avg_pool2d(x, 1))
            return nn.Conv2d(c, c, 1), lambda m, x, y: x * torch.sigmoid(m(mean(x)))
        if op == "constant":
            k = nn.ParameterList([nn.Parameter(torch.randn([(1, 1, 1, 1), (1, c, 1, 1), (1, c, h, w)][rand(0, 3)]))])
            return k, [lambda m, x, y: x + m[0], lambda m, x, y: x * m[0], lambda m, x, y: x - m[0],
                       lambda m, x, y: m[0] - x][rand(0, 4)]
        if op == "pad":
            sides = [rand(0, 3) for _ in range(4)]
            return None, lambda m, x, y: F.pad(x, sides)
        if op == "slice":
            axis = rand(1, 4)
            return None, lambda m, x, y: x.narrow(axis, 1, x.shape[axis] - 1)
        if op == "permute":
            order = [0] + [int(i) + 1 for i in rng.permutation(3)]
            return None, lambda m, x, y: x.permute(*order)
        if op == "swap":
            return None, lambda m, x, y: torch.cat(x.split([1, c - 1], 1)[::-1], 1)
        if op == "shuffle" and c % 2 == 0:
            return None, lambda m, x, y: x.view(1, 2, c // 2, h, w).transpose(1, 2).reshape(1, c, h, w)
        simple = {"act": lambda m, x, y: act(x), "add": lambda m, x, y: act(x + y), "mul": lambda m, x, y: x * y,
                  "sub": lambda m, x, y: x - y, "max": lambda m, x, y: torch.maximum(x, y),
                  "concat": lambda m, x, y: torch.cat([x, y], 1),
                  "nearest": lambda m, x, y: F.interpolate(x, scale_factor=2, mode="nearest"),
                  "bilinear": lambda m, x, y: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False),
                  "globalmax": lambda m, x, y: F.adaptive_max_pool2d(x, 1),
                  "amax": lambda m, x, y: x.amax((2, 3), keepdim=True),
                  "mean": lambda m, x, y: x.mean((2, 3), keepdim=True)}
        return (None, simple[op]) if op in simple else (None, None)

    ops = ["conv", "dw", "group", "maxpool", "avgpool", "act", "add", "mul", "concat", "pad", "nearest", "bilinear",
           "slice", "swap", "tconv", "gate", "sub", "max", "constant", "permute", "prelu", "globalmax", "bnconv",
           "shuffle", "mean", "amax"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps, self.parts = [], nn.ModuleList()
            tensors = [torch.zeros(shape)]
            for _ in range(rand(2, 8)):
                # After the input, a convolution: ONNX Runtime quantizes the
                # other operators only behind a quantized one, and a model
                # with a float input is refused.
                source = len(tensors) - 1 if chance(0.75) else rand(min(1, len(tensors) - 1), len(tensors))
                x, op = tensors[source], str(rng.choice(ops)) if len(tensors) > 1 else "conv"
                fits = [i for i, t in enumerate(tensors) if i != source and
                        (t.shape[2:] == x.shape[2:] if op == "concat" else t.shape == x.shape)]
                if op in ("add", "mul", "sub", "max", "concat") and not fits:
                    continue
                other = int(rng.choice(fits)) if fits else source
                module, function = step(op, *x.shape[1:])
                if function is None:
                    continue
                try:
                    with torch.no_grad():
                        y = function(module.eval() if module is not None else None, x, tensors[other])
                except (RuntimeError, ValueError):      # the kernel does not fit
                    continue
                if y.numel() > 5000 or min(y.shape) < 1:
                    continue
                self.parts.append(module if module is not None else nn.Identity())
                self.steps.append((function, len(self.parts) - 1, source, other))
                tensors.append(y)
            last = tensors[-1]
            self.tail = str(rng.choice(["map", "dense", "pooled", "two", "conv"]))
            self.dense = nn.Linear(last.shape[1] if self.tail == "pooled" else last[0].numel(), 5)
            self.second = nn.Linear(5, 3)
            self.point = nn.Conv2d(last.shape[1], 2, 1)
            for p in self.parameters():
                p.data = torch.randn(p.shape) * 0.5

        def forward(self, x):
            tensors = [x]
            for function, part, source, other in self.steps:
                tensors.append(function(self.parts[part], tensors[source], tensors[other]))
            y = tensors[-1]
            if self.tail == "dense":
                return self.dense(y.flatten(1))
            if self.tail == "pooled":
                return self.dense(F.adaptive_avg_pool2d(y, 1).flatten(1))
            if self.tail == "two":
                return self.second(F.relu(self.dense(y.flatten(1))))
            return self.point(y) if self.tail == "conv" else y

    return Net()


def network_1d(torch, rng, shape):
    """The same for an input of [1, C, L]: PyTorch's 1D layers."""
    nn, F = torch.nn, torch.nn.functional

    def rand(lo, hi):
        return int(rng.integers(lo, hi))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps, self.parts, x = [], nn.ModuleList(), torch.zeros(shape)
            for k in range(rand(2, 7)):
                c, length = x.shape[1:]
                kernel, stride, act = rand(1, min(length, 6) + 1), rand(1, 4), [F.relu, torch.tanh, lambda v: v][rand(0, 3)]
                pad, op = rand(0, kernel // 2 + 1), "conv" if k == 0 else str(rng.choice(
                    ["conv", "dw", "tconv", "residual", "gate", "maxpool", "avgpool", "scale", "slice", "pad", "concat", "prelu"]))
                part, function = nn.Identity(), None
                if op == "conv":
                    part = nn.Conv1d(c, rand(1, 9), kernel, stride, pad, dilation=rand(1, 3))
                    function = lambda m, v, act=act: act(m(v))
                elif op == "dw":
                    part = nn.Conv1d(c, c * rand(1, 3), kernel, stride, pad, groups=c)
                    function = lambda m, v, act=act: act(m(v))
                elif op == "tconv":
                    part = nn.ConvTranspose1d(c, rand(1, 5), kernel, stride, pad)
                    function = lambda m, v, act=act: act(m(v))
                elif op == "residual":
                    part = nn.Conv1d(c, c, 3, padding=1)
                    function = lambda m, v, act=act: act(v + m(v))
                elif op == "gate":
                    part = nn.Conv1d(c, c, 1)
                    function = lambda m, v: v * torch.sigmoid(m(v.mean(2, keepdim=True)))
                elif op == "maxpool":
                    function = lambda m, v, a=(kernel, stride, pad): F.max_pool1d(v, *a)
                elif op == "avgpool":
                    function = lambda m, v, a=(kernel, stride, pad): F.avg_pool1d(v, *a)
                elif op == "scale":
                    part = nn.ParameterList([nn.Parameter(torch.randn([(1, 1, 1), (1, c, 1), (1, c, length)][rand(0, 3)]))])
                    function = lambda m, v: v * m[0]
                elif op == "slice":
                    function = lambda m, v, axis=rand(1, 3): v.narrow(axis, 1, v.shape[axis] - 1)
                elif op == "pad":
                    function = lambda m, v, a=(rand(0, 3), rand(0, 3)): F.pad(v, a)
                elif op == "concat":
                    function = lambda m, v: torch.cat([v, torch.sigmoid(v)], 1)
                elif op == "prelu":
                    part = nn.PReLU(c)
                    function = lambda m, v: m(v)
                try:
                    with torch.no_grad():
                        y = function(part.eval(), x)
                except (RuntimeError, ValueError):      # the kernel does not fit
                    continue
                if min(y.shape) < 1 or y.numel() > 3000:
                    continue
                self.parts.append(part)
                self.steps.append((function, len(self.parts) - 1))
                x = y
            self.tail = str(rng.choice(["map", "dense", "pooled", "conv"]))
            self.dense = nn.Linear(x.shape[1] if self.tail == "pooled" else x[0].numel(), 5)
            self.point = nn.Conv1d(x.shape[1], 2, 1)
            for p in self.parameters():
                p.data = torch.randn(p.shape) * 0.5

        def forward(self, x):
            for function, part in self.steps:
                x = function(self.parts[part], x)
            if self.tail == "dense":
                return self.dense(x.flatten(1))
            if self.tail == "pooled":
                return self.dense(F.adaptive_avg_pool1d(x, 1).squeeze(-1))
            return self.point(x) if self.tail == "conv" else x

    return Net()


def run_seed(T, seed, directory):
    """(verdict, detail) for one model."""
    import numpy as np
    import onnxruntime
    import torch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    shape = (1, int(rng.integers(1, 5)), int(rng.integers(3, 13)), int(rng.integers(3, 13)))
    fmt, per_channel = str(rng.choice(["QDQ", "QOperator"], p=[0.75, 0.25])), bool(rng.random() < 0.5)
    opset = int(rng.choice([13, 14, 17]))
    if rng.random() < 0.25:
        shape = (1, shape[1], int(rng.integers(3, 41)))
        net = network_1d(torch, rng, shape)
    else:
        net = network(torch, rng, shape)
    try:
        path = T.export_and_quantize(net, shape, directory, fmt, per_channel, "m", opset=opset)
    except Exception as e:      # the exporter's or the quantizer's own limits
        return "not converted", f"{type(e).__name__}: {str(e)[:80]}"
    try:
        layers = T.ti.parse_onnx_model(path)
        exe, _ = T.compile_model(layers, directory, "m")
    except ValueError as e:
        return "refused", str(e)
    except subprocess.CalledProcessError as e:
        return "DOES NOT COMPILE", f"{fmt} {[l.op_type for l in layers]} {str(e)[-100:]}"
    try:
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as e:      # an operator it does not have in this form
        return "no reference", str(e)
    first, last = next(l for l in layers if -1 in l.sources), layers[-1]
    grids = [(name, scale, zero) for name, scale, zero in first.inputs] or [
        (first.input_name, first.input_scale, first.input_zp), (first.input_b_name, first.input_b_scale, first.input_b_zp)]
    _, scale, zero = grids[first.sources.index(-1)]
    want, got = [], []
    for _ in range(6):
        q = np.clip(np.rint(rng.standard_normal(shape) / scale) + zero, -128, 127).astype(int)
        y = session.run(None, {session.get_inputs()[0].name: ((q - zero) * scale).astype(np.float32)})[0]
        y = np.clip(np.rint(y / last.output_scale) + last.output_zp, -128, 127).astype(int)
        want.append(np.moveaxis(y, 1, -1).reshape(-1))
        text = " ".join(map(str, np.moveaxis(q, 1, -1).reshape(-1)))
        ran = subprocess.run([exe], input=text, capture_output=True, text=True, check=True)
        got.append(np.array([int(v) for v in ran.stdout.split()]))
    want, got = np.array(want), np.array(got)
    what = f"{fmt} {[l.op_type for l in layers]}"
    if want.shape != got.shape:
        return "DIFFERS", f"{what} {got.shape} outputs, not {want.shape}"
    off = np.abs(want - got)
    if off.mean() > MEAN_LIMIT or off.max() > MAX_LIMIT:
        return "DIFFERS", f"{what} by up to {off.max()}, {off.mean():.2f} on average"
    return "equal" if not off.any() else "equal within rounding", ""


def load():
    import onnxruntime
    import torch
    import test_import_onnx as T
    torch.set_num_threads(1)
    onnxruntime.set_default_logger_severity(4)
    return lambda seed, directory: run_seed(T, seed, directory)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import random_model_runs
    sys.exit(random_model_runs.main(__file__, load))
