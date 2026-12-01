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

"""Golden backward passes and sparse updates for cpp/qtrain.hpp, from
PyTorch's autograd.

Each case is one int8 layer (pointwise, convolution or depthwise) with per-channel weight
scales, an int8 input, int32 biases and a set of output deltas. The layer is
rebuilt in float64 as its dequantized self,

    x = s_x * (x_q - zp),  W = s_w * W_q,  b = s_x * s_w * b_q,

and autograd differentiates L = -sum(z * delta) (so -dL/dz = delta, the
library's convention). The expected results are the input deltas -dL/dx and
the integer parameters after one SGD step taken in real units:

    b_q += round(lr * -dL/db / (s_x * s_w)),  W_q += round(lr * -dL/dW / s_w)

rounded half away from zero, weights saturated to [-127, 127] and biases to
int32. None of this uses qtrain.hpp's formulas: autograd does the chain rule,
so a transposed index, a missing scale or a padding mistake in the C++ shows
up as a mismatch.

The pool cases (max and average, padded or not, global) check only the
input deltas, the pools having no parameters.

A step whose fractional part is within 1e-7 of one half could round either
way after the C++ sums in another order, so the learning rate is nudged
until no step is that close. One case sets weights next to the rails and a
bias next to the int32 limits so that saturation is exercised.

Needs torch in a venv, never the system Python; not run in CI
(apps/import_onnx/.venv has it):

    python gen_qtrain_golden.py qtrain_golden.hpp
"""

import itertools
import sys

import numpy as np
import torch
import torch.nn.functional as F

with open(__file__) as _source:
    LICENSE = "".join(itertools.takewhile(lambda line: line.startswith("#"), _source))

INT32_MAX = 2**31 - 1
INT32_MIN = -(2**31)


def round_half_away(u):
    return np.sign(u) * np.floor(np.abs(u) + 0.5)


def near_tie(u):
    frac = np.abs(u) - np.floor(np.abs(u))
    return bool(np.any(np.abs(frac - 0.5) < 1e-7))


def pointwise_grads(c):
    x = torch.tensor(c["sx"] * (c["x"].astype(np.float64) - c["zp"]), requires_grad=True)
    w = torch.tensor(c["sw"][:, None] * c["w"].astype(np.float64), requires_grad=True)
    b = torch.tensor(c["sx"] * c["sw"] * c["b"].astype(np.float64), requires_grad=True)
    z = x.reshape(c["P"], c["In"]) @ w.T + b
    loss = -(z * torch.tensor(c["delta"].reshape(c["P"], c["Out"]))).sum()
    loss.backward()
    return -x.grad.numpy().ravel(), -w.grad.numpy(), -b.grad.numpy()


def depthwise_grads(c):
    H, W, C, KH, KW = c["H"], c["W"], c["C"], c["KH"], c["KW"]
    x = torch.tensor(c["sx"] * (c["x"].astype(np.float64) - c["zp"]).reshape(1, H, W, C), requires_grad=True)
    w = torch.tensor(c["sw"][:, None] * c["w"].astype(np.float64), requires_grad=True)
    b = torch.tensor(c["sx"] * c["sw"] * c["b"].astype(np.float64), requires_grad=True)
    pt, pb, pl, pr = c["pad"]
    xp = F.pad(x.permute(0, 3, 1, 2), (pl, pr, pt, pb))
    z = F.conv2d(xp, w.reshape(C, 1, KH, KW), b, stride=c["stride"], groups=C)
    delta = torch.tensor(c["delta"].reshape(1, c["OH"], c["OW"], C)).permute(0, 3, 1, 2)
    assert z.shape == delta.shape, (z.shape, delta.shape)
    loss = -(z * delta).sum()
    loss.backward()
    return -x.grad.numpy().ravel(), -w.grad.numpy(), -b.grad.numpy()


def conv_grads(c):
    H, W, C, KH, KW, Fn = c["H"], c["W"], c["C"], c["KH"], c["KW"], c["F"]
    x = torch.tensor(c["sx"] * (c["x"].astype(np.float64) - c["zp"]).reshape(1, H, W, C), requires_grad=True)
    w = torch.tensor(c["sw"][:, None] * c["w"].astype(np.float64), requires_grad=True)
    b = torch.tensor(c["sx"] * c["sw"] * c["b"].astype(np.float64), requires_grad=True)
    pt, pb, pl, pr = c["pad"]
    xp = F.pad(x.permute(0, 3, 1, 2), (pl, pr, pt, pb))
    # OHWI -> OIHW
    z = F.conv2d(xp, w.reshape(Fn, KH, KW, C).permute(0, 3, 1, 2), b, stride=c["stride"])
    delta = torch.tensor(c["delta"].reshape(1, c["OH"], c["OW"], Fn)).permute(0, 3, 1, 2)
    assert z.shape == delta.shape, (z.shape, delta.shape)
    loss = -(z * delta).sum()
    loss.backward()
    return -x.grad.numpy().ravel(), -w.grad.numpy(), -b.grad.numpy()


def expected(c):
    grads = {"pw": pointwise_grads, "dw": depthwise_grads, "conv": conv_grads}[c["kind"]]
    in_delta, gw, gb = grads(c)
    lr = c["lr"]
    while True:
        bias_units = lr * gb / (c["sx"] * c["sw"])
        weight_units = lr * gw / c["sw"][:, None]
        rows = range(c["sw"].size) if c["channels"] is None else c["channels"]
        if not near_tie(bias_units) and not near_tie(weight_units[list(rows)]):
            break
        lr *= 1.000137
    c["lr"] = lr
    b = np.clip(c["b"].astype(np.int64) + round_half_away(bias_units).astype(np.int64), INT32_MIN, INT32_MAX)
    w = c["w"].astype(np.int64).copy()
    for o in rows:
        w[o] = np.clip(w[o] + round_half_away(weight_units[o]).astype(np.int64), -127, 127)
    c["in_delta"], c["new_b"], c["new_w"] = in_delta, b, w
    c["weight_units"] = weight_units


def make_case(rng, name, kind, dims, zp, channels, weight_step, saturate=False):
    c = {"name": name, "kind": kind, "zp": zp, "channels": channels}
    c.update(dims)
    if kind == "pw":
        nin, nout, npix = dims["In"], dims["Out"], dims["P"]
        c["x"] = rng.integers(-128, 128, npix * nin)
        c["w"] = rng.integers(-127, 128, (nout, nin))
        out_size = npix * nout
    else:
        H, W, C, KH, KW = dims["H"], dims["W"], dims["C"], dims["KH"], dims["KW"]
        pt, pb, pl, pr = dims["pad"]
        sh, sw_ = dims["stride"]
        c["OH"] = (H + pt + pb - KH) // sh + 1
        c["OW"] = (W + pl + pr - KW) // sw_ + 1
        c["x"] = rng.integers(-128, 128, H * W * C)
        nout = C if kind == "dw" else dims["F"]
        c["w"] = rng.integers(-127, 128, (nout, KH * KW * (1 if kind == "dw" else C)))
        out_size = c["OH"] * c["OW"] * nout
    c["sx"] = float(rng.uniform(0.01, 0.08))
    c["sw"] = rng.uniform(0.002, 0.02, nout)
    c["b"] = rng.integers(-20000, 20000, nout)
    delta = rng.standard_normal(out_size) * 0.05
    delta[rng.random(out_size) < 0.3] = 0.0      # masked outputs
    c["delta"] = delta
    # Choose the learning rate so the median weight step is weight_step LSBs.
    c["lr"] = 1.0
    expected(c)
    median = float(np.median(np.abs(c["weight_units"])))
    c["lr"] = weight_step / median
    if saturate:
        c["w"][0, :4] = [126, -126, 125, -125]
        c["w"][1, :2] = [127, -127]
    expected(c)
    if saturate:
        # Put one bias next to the int32 limit its step pushes it toward.
        steps = c["new_b"] - c["b"]
        o = int(np.argmax(np.abs(steps)))
        c["b"][o] = INT32_MAX - 1 if steps[o] > 0 else INT32_MIN + 1
        expected(c)
        assert c["new_b"][o] in (INT32_MAX, INT32_MIN), "bias did not saturate"
        assert np.any(np.abs(c["new_w"]) == 127), "no weight saturated"
    return c


CASE_STRUCT = """    struct Case
    {
        int8_t inputZeroPoint;
        double inputScale;
        double learningRate;
        const double* weightScales;
        const int8_t* input;
        const int8_t* weights;
        const int32_t* biases;
        const double* outputDeltas;
        const uint16_t* channels;      // nullptr: every channel
        std::size_t channelCount;
        const double* expectedInputDeltas;
        const int8_t* expectedWeights;
        const int32_t* expectedBiases;
        std::size_t inputSize;
        std::size_t outputSize;
        std::size_t channelsOut;
        std::size_t weightCount;
    };"""


def ints(values):
    return ", ".join(str(int(v)) for v in np.asarray(values).ravel())


def doubles(values):
    return ", ".join(repr(float(v)) for v in np.asarray(values).ravel())


def emit(c):
    lines = [f"    namespace {c['name']}", "    {"]
    if c["kind"] == "pw":
        lines.append(f"        constexpr std::size_t Pixels = {c['P']}, InChannels = {c['In']}, OutChannels = {c['Out']};")
    elif c["kind"] == "conv":
        pt, pb, pl, pr = c["pad"]
        lines.append(f"        constexpr std::size_t H = {c['H']}, W = {c['W']}, InChannels = {c['C']}, KH = {c['KH']}, "
                     f"KW = {c['KW']}, Filters = {c['F']};")
        lines.append(f"        constexpr std::size_t StrideH = {c['stride'][0]}, StrideW = {c['stride'][1]};")
        lines.append(f"        constexpr std::size_t PadTop = {pt}, PadBottom = {pb}, PadLeft = {pl}, PadRight = {pr};")
    else:
        pt, pb, pl, pr = c["pad"]
        lines.append(f"        constexpr std::size_t H = {c['H']}, W = {c['W']}, Channels = {c['C']}, KH = {c['KH']}, KW = {c['KW']};")
        lines.append(f"        constexpr std::size_t StrideH = {c['stride'][0]}, StrideW = {c['stride'][1]};")
        lines.append(f"        constexpr std::size_t PadTop = {pt}, PadBottom = {pb}, PadLeft = {pl}, PadRight = {pr};")
    lines.append(f"        constexpr int8_t kInputZeroPoint = {c['zp']};")
    lines.append(f"        constexpr double kInputScale = {c['sx']!r};")
    lines.append(f"        constexpr double kLearningRate = {c['lr']!r};")
    lines.append(f"        constexpr double kWeightScales[] = {{{doubles(c['sw'])}}};")
    lines.append(f"        constexpr int8_t kInput[] = {{{ints(c['x'])}}};")
    lines.append(f"        constexpr int8_t kWeights[] = {{{ints(c['w'])}}};")
    lines.append(f"        constexpr int32_t kBiases[] = {{{ints(c['b'])}}};")
    lines.append(f"        constexpr double kOutputDeltas[] = {{{doubles(c['delta'])}}};")
    if c["channels"] is None:
        lines.append("        constexpr bool kAllChannels = true;")
        lines.append("        constexpr uint16_t kChannels[] = {0};")
    else:
        lines.append("        constexpr bool kAllChannels = false;")
        lines.append(f"        constexpr uint16_t kChannels[] = {{{ints(c['channels'])}}};")
    lines.append(f"        constexpr double kExpectedInputDeltas[] = {{{doubles(c['in_delta'])}}};")
    lines.append(f"        constexpr int8_t kExpectedWeights[] = {{{ints(c['new_w'])}}};")
    lines.append(f"        constexpr int32_t kExpectedBiases[] = {{{ints(c['new_b'])}}};")
    listed = 0 if c["channels"] is None else len(c["channels"])
    lines.append("        constexpr Case kCase = {")
    lines.append("            kInputZeroPoint, kInputScale, kLearningRate, kWeightScales, kInput, kWeights, kBiases,")
    lines.append(f"            kOutputDeltas, kAllChannels ? nullptr : kChannels, {listed}, kExpectedInputDeltas,")
    lines.append("            kExpectedWeights, kExpectedBiases,")
    lines.append(f"            sizeof(kInput), sizeof(kOutputDeltas) / sizeof(double), sizeof(kBiases) / sizeof(int32_t),")
    lines.append("            sizeof(kWeights)};")
    lines.append("    }")
    return "\n".join(lines)


POOL_STRUCT = """    struct PoolCase
    {
        const int8_t* input;
        const int8_t* output;
        const double* outputDeltas;
        const double* expectedInputDeltas;
        std::size_t inputSize;
        std::size_t outputSize;
    };"""


def make_pool(rng, name, kind, dims):
    """A max or average pool: the expected input deltas from autograd. The
    max pool's inputs take a few values only, so windows hold ties, which
    torch (like the C++) resolves to the first maximum in the window."""
    H, W, C, KH, KW = dims["H"], dims["W"], dims["C"], dims["KH"], dims["KW"]
    pt, pb, pl, pr = dims["pad"]
    sh, sw_ = dims["stride"]
    OH = (H + pt + pb - KH) // sh + 1
    OW = (W + pl + pr - KW) // sw_ + 1
    xq = rng.integers(-3, 3, H * W * C) if kind == "max" else rng.integers(-128, 128, H * W * C)
    x = torch.tensor(xq.astype(np.float64).reshape(1, H, W, C), requires_grad=True)
    xn = x.permute(0, 3, 1, 2)
    if kind == "max":
        xn = F.pad(xn, (pl, pr, pt, pb), value=-1e9)
        y = F.max_pool2d(xn, (KH, KW), stride=(sh, sw_))
    else:
        # count_include_pad=False needs symmetric padding in torch: pad by hand
        # and divide by the window's real tap count.
        ones = F.pad(torch.ones(1, C, H, W), (pl, pr, pt, pb))
        xs = F.pad(xn, (pl, pr, pt, pb))
        y = F.avg_pool2d(xs, (KH, KW), stride=(sh, sw_)) / F.avg_pool2d(ones, (KH, KW), stride=(sh, sw_))
    delta = rng.standard_normal(OH * OW * C)
    yq = y.detach().permute(0, 2, 3, 1).numpy().ravel()
    loss = -(y * torch.tensor(delta.reshape(1, OH, OW, C)).permute(0, 3, 1, 2)).sum()
    loss.backward()
    lines = [f"    namespace {name}", "    {"]
    lines.append(f"        constexpr std::size_t H = {H}, W = {W}, Channels = {C}, KH = {KH}, KW = {KW};")
    lines.append(f"        constexpr std::size_t StrideH = {sh}, StrideW = {sw_};")
    lines.append(f"        constexpr std::size_t PadTop = {pt}, PadBottom = {pb}, PadLeft = {pl}, PadRight = {pr};")
    lines.append(f"        constexpr int8_t kInput[] = {{{ints(xq)}}};")
    out = yq if kind == "max" else np.zeros(OH * OW * C)
    lines.append(f"        constexpr int8_t kOutput[] = {{{ints(out)}}};")
    lines.append(f"        constexpr double kOutputDeltas[] = {{{doubles(delta)}}};")
    lines.append(f"        constexpr double kExpectedInputDeltas[] = {{{doubles(-x.grad.numpy().ravel())}}};")
    lines.append(f"        constexpr PoolCase kCase = {{kInput, kOutput, kOutputDeltas, kExpectedInputDeltas, "
                 f"{H * W * C}, {OH * OW * C}}};")
    lines.append("    }")
    return "\n".join(lines)


def main(path):
    rng = np.random.default_rng(20261201)
    torch.set_default_dtype(torch.float64)
    cases = [
        make_case(rng, "dense", "pw", {"P": 1, "In": 24, "Out": 10}, -128, None, 1.5),
        make_case(rng, "pointwise_pixels", "pw", {"P": 9, "In": 6, "Out": 8}, 3, [1, 4, 6], 2.0),
        make_case(rng, "dense_saturate", "pw", {"P": 1, "In": 8, "Out": 4}, -128, None, 6.0, saturate=True),
        make_case(rng, "depthwise_padded", "dw",
                  {"H": 5, "W": 5, "C": 4, "KH": 3, "KW": 3, "stride": (1, 1), "pad": (1, 1, 1, 1)},
                  -128, None, 1.5),
        make_case(rng, "depthwise_strided", "dw",
                  {"H": 7, "W": 6, "C": 3, "KH": 3, "KW": 2, "stride": (2, 1), "pad": (0, 1, 1, 0)},
                  -5, [2, 0], 2.0),
        make_case(rng, "conv_padded", "conv",
                  {"H": 5, "W": 4, "C": 3, "F": 4, "KH": 3, "KW": 3, "stride": (1, 1), "pad": (1, 1, 1, 1)},
                  -128, None, 1.5),
        make_case(rng, "conv_strided", "conv",
                  {"H": 7, "W": 6, "C": 2, "F": 5, "KH": 3, "KW": 2, "stride": (2, 2), "pad": (1, 0, 0, 1)},
                  7, [4, 1], 2.0),
    ]
    pools = [
        make_pool(rng, "maxpool", "max", {"H": 6, "W": 6, "C": 3, "KH": 2, "KW": 2, "stride": (2, 2),
                                          "pad": (0, 0, 0, 0)}),
        make_pool(rng, "maxpool_padded", "max", {"H": 5, "W": 5, "C": 2, "KH": 3, "KW": 3, "stride": (2, 2),
                                                 "pad": (1, 1, 1, 1)}),
        make_pool(rng, "avgpool_padded", "avg", {"H": 5, "W": 6, "C": 2, "KH": 3, "KW": 2, "stride": (2, 2),
                                                 "pad": (1, 1, 0, 1)}),
        make_pool(rng, "global_avgpool", "avg", {"H": 3, "W": 4, "C": 5, "KH": 3, "KW": 4, "stride": (1, 1),
                                                 "pad": (0, 0, 0, 0)}),
    ]
    changed = sum(int(np.sum(c["new_w"] != c["w"])) for c in cases)
    total = sum(c["w"].size for c in cases)
    body = "\n\n".join([emit(c) for c in cases] + pools)
    comment = LICENSE.replace("# ", "* ").replace("#", "*")
    with open(path, "w") as out:
        out.write("/**\n" + comment + "*/\n\n")
        out.write(f"// Generated by gen_qtrain_golden.py from PyTorch {torch.__version__} autograd. Do not edit.\n\n")
        out.write("#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\n")
        out.write("namespace qtrain_golden\n{\n" + CASE_STRUCT + "\n\n" + POOL_STRUCT + "\n\n" + body + "\n}\n")
    print(f"wrote {path}: {len(cases)} cases, {changed} of {total} weights changed")


if __name__ == "__main__":
    main(sys.argv[1])
