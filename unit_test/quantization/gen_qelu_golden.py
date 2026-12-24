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

"""Golden int8 ELU tables for buildQEluLUT, from TensorFlow Lite Micro.

TFLiteConverter keeps ELU in float, so an int8 model carries DEQUANTIZE ->
ELU -> QUANTIZE. This converts a single-op Keras ELU model, writes other input
and output scales into its quantization parameters, runs every int8 input
through TFLite Micro and writes qelu_golden.hpp: per case the two scales (as
float32 bits), the zero points and the 256-entry table. Besides cases at
random scales it builds cases where a table computed another way differs from
TFLite Micro's, so the unit test fails if buildQEluLUT drifts that way:

* the function's value multiplied by 1 / output_scale (as TensorFlow Lite's
  table builder for its other int8 activations does) instead of divided by
  output_scale;
* exp(x) - 1 in float instead of expm1(x), which loses the low bits of a
  small x.

A case with scales 2^-4 and 2^-3 puts half of the positive outputs exactly
between two steps, which TFLite Micro rounds away from zero.

Each of the two moves a table entry only when the entry sits on a rounding tie, so the
generator picks an input where the evaluations differ and sets the output
scale to put that entry's tie between them.

Needs tensorflow and tflite-micro in a venv, never the system Python; not run
in CI (apps/import_tflite/.venv has them):

    python gen_qelu_golden.py qelu_golden.hpp
"""

import itertools
import math
import os
import struct
import sys
from importlib.metadata import version

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from tflite_micro.python.tflite_micro import runtime  # noqa: E402

with open(__file__) as _source:
    LICENSE = "".join(itertools.takewhile(lambda line: line.startswith("#"), _source))

f = np.float32
RANDOM_CASES = 5
VARIANTS = ("reciprocal", "exp")
VARIANT_CASES = 2     # per variant


def convert():
    x = tf.keras.Input((256,))
    y = tf.keras.layers.Activation("elu")(x)
    rng = np.random.default_rng(1)

    def representative():
        for _ in range(64):
            yield [rng.standard_normal((1, 256)).astype(np.float32)]

    c = tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(x, y))
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = representative
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    return bytearray(c.convert())


def tflm(blob):
    it = runtime.Interpreter.from_bytes(bytes(blob))
    it.set_input(np.arange(-128, 128, dtype=np.int8).reshape(1, 256), 0)
    it.invoke()
    return [int(v) for v in it.get_output(0).reshape(-1)]


def elu(x, variant):
    if x >= 0:
        return x
    if variant == "exp":
        return f(f(math.exp(float(x))) - f(1.0))
    return f(math.expm1(float(x)))


def table(s_in, z_in, s_out, z_out, variant=None):
    inv = f(f(1.0) / s_out)
    out = []
    for v in range(-128, 128):
        y = elu(f(s_in * f(v - z_in)), variant)
        r = float(f(y * inv) if variant == "reciprocal" else f(y / s_out))
        q = math.floor(abs(r) + 0.5) * (1 if r >= 0 else -1) + z_out
        out.append(max(-128, min(127, q)))
    return out


def tie_scales(z_in, z_out, variant, rng):
    """(s_in, s_out) where the variant's table differs from the reference
    evaluation's, or None for this draw."""
    s_in = f(10 ** rng.uniform(-2.5, -0.5))
    v = int(rng.integers(-128, z_in))
    y = elu(f(s_in * f(v - z_in)), None)
    room = z_out + 128
    k = int(rng.integers(10, min(room, 100)))
    s_out = f(abs(float(y)) / (k + 0.5))
    for _ in range(64):
        if table(s_in, z_in, s_out, z_out) != table(s_in, z_in, s_out, z_out, variant):
            return s_in, s_out
        s_out = np.nextafter(s_out, f(np.inf) if rng.integers(2) else f(0), dtype=np.float32)
    return None


def cases(rng):
    blob = convert()
    it = tf.lite.Interpreter(model_content=bytes(blob))
    s_in0, z_in = it.get_input_details()[0]["quantization"]
    s_out0, z_out = it.get_output_details()[0]["quantization"]
    offsets = []
    for s in (s_in0, s_out0):
        pattern = struct.pack("<f", float(s))
        assert blob.count(pattern) == 1
        offsets.append(blob.index(pattern))

    def run(s_in, s_out):
        blob[offsets[0]:offsets[0] + 4] = struct.pack("<f", float(s_in))
        blob[offsets[1]:offsets[1] + 4] = struct.pack("<f", float(s_out))
        return tflm(blob)

    found = []
    s_in, s_out = f(0.0625), f(0.125)
    found.append(("ties", s_in, z_in, s_out, z_out, run(s_in, s_out)))
    while len(found) < 1 + RANDOM_CASES:
        s_in = f(10 ** rng.uniform(-3.5, 0))
        s_out = f(s_in * f(10 ** rng.uniform(-0.6, 0.4)))
        lut = run(s_in, s_out)
        assert lut == table(s_in, z_in, s_out, z_out)
        found.append((None, s_in, z_in, s_out, z_out, lut))
    for variant in VARIANTS:
        count = 0
        for _ in range(5000):
            scales = tie_scales(z_in, z_out, variant, rng)
            if scales is None:
                continue
            lut = run(*scales)
            if lut == table(scales[0], z_in, scales[1], z_out):
                found.append((variant, scales[0], z_in, scales[1], z_out, lut))
                count += 1
                if count == VARIANT_CASES:
                    break
        assert count == VARIANT_CASES, f"found {count} cases for {variant}"
    return found


def main(path):
    rng = np.random.default_rng(29)
    license = [line[2:] if line.startswith("# ") else line[1:] for line in LICENSE.strip().splitlines()]
    out = ["/**"] + ["* " + line if line else "*" for line in license] + ["*/", "",
           "// Generated by gen_qelu_golden.py from TensorFlow Lite Micro's DEQUANTIZE ->",
           f"// ELU -> QUANTIZE (tflite-micro {version('tflite-micro')}). Do not edit.", "", "#pragma once", "",
           "#include <cstddef>", "#include <cstdint>", "", "namespace qelu_golden", "{",
           "    struct Case", "    {", "        uint32_t inputScaleBits;", "        int32_t inputZeroPoint;",
           "        uint32_t outputScaleBits;", "        int32_t outputZeroPoint;", "        int8_t table[256];",
           "    };", "", "    const Case kCases[] = {"]
    why = {None: "random scales", "ties": "rounding ties", "reciprocal": "multiplying by 1 / output_scale gives another table",
           "exp": "exp(x) - 1 in float gives another table"}
    found = cases(rng)
    for variant, s_in, z_in, s_out, z_out, lut in found:
        out.append(f"        // {why[variant]}; input scale {float(s_in)!r}, output scale {float(s_out)!r}")
        out.append(f"        {{0x{int(s_in.view(np.uint32)):08X}u, {z_in}, 0x{int(s_out.view(np.uint32)):08X}u, "
                   f"{z_out}, {{")
        vals = [str(v) for v in lut]
        for start in range(0, 256, 16):
            out.append("            " + ", ".join(vals[start:start + 16]) + ",")
        out.append("        }},")
    out += ["    };", "", f"    constexpr std::size_t kCaseCount = {len(found)};", "}"]
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"{len(found)} cases, {len(found) - RANDOM_CASES - 1} separating")


if __name__ == "__main__":
    main(sys.argv[1])
