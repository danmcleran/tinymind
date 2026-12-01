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

"""Golden int8 GELU tables for buildQGeluLUT, from TensorFlow Lite's own
GELU kernel (TFLite Micro has none).

Converts a single-op Keras GELU model (exact and tanh-approximate) to int8,
writes other input and output scales into its quantization parameters, runs
every int8 input through tf.lite.Interpreter's reference kernels and writes
qgelu_golden.hpp: per case the two scales (as float32 bits), the zero points,
the form and the 256-entry table. Besides cases at random scales it builds
cases where a table computed another way differs from TensorFlow Lite's, so
the unit test fails if buildQGeluLUT drifts that way:

* approximate, with x + 0.044715 x^3 fused into one multiply-add (FMA
  contraction, which -ffp-contract=fast on an FMA target would do);
* exact, with GELU evaluated in double instead of float.

Either changes GELU by an ulp or so, which moves a table entry only when the
entry sits on a rounding tie: at random scales about one entry in 400,000.
So the generator picks an input where the two evaluations differ and sets
the output scale to put that entry's tie between them, then keeps the case
only if TensorFlow Lite's table matches the float evaluation and the other
evaluation's table differs from it.

Needs tensorflow in a venv, never the system Python; not run in CI
(apps/import_tflite/.venv has it):

    python gen_qgelu_golden.py qgelu_golden.hpp
"""

import itertools
import math
import os
import struct
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402

with open(__file__) as _source:
    LICENSE = "".join(itertools.takewhile(lambda line: line.startswith("#"), _source))

f = np.float32
K, C, H = f(math.sqrt(2.0 / math.pi)), f(0.044715), f(math.sqrt(0.5))
RANDOM_CASES = 4      # per form
VARIANT_CASES = 3     # per form: tables the other evaluation gets wrong


def convert(approximate):
    x = tf.keras.Input((256,))
    y = tf.keras.layers.Lambda(lambda t: tf.nn.gelu(t, approximate=approximate))(x)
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


def reference(blob):
    it = tf.lite.Interpreter(model_content=bytes(blob),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(i["index"], np.arange(-128, 128, dtype=np.int8).reshape(1, 256))
    it.invoke()
    (s_in, z_in), (s_out, z_out) = i["quantization"], o["quantization"]
    return [int(v) for v in it.get_tensor(o["index"]).reshape(-1)], f(s_in), int(z_in), f(s_out), int(z_out)


def gelu(x, approximate, variant):
    """GELU of float32 x as TensorFlow Lite evaluates it (float32), or with
    variant: the cubic term fused (approximate) or in double (exact)."""
    if approximate:
        cx2 = f(f(C * x) * x)
        if variant:
            inner = f(float(cx2) * float(x) + float(x))         # one rounding: fma(cx2, x, x)
        else:
            inner = f(x + f(cx2 * x))
        return f(f(f(0.5) * x) * f(f(1.0) + f(math.tanh(float(f(K * inner))))))
    if variant:
        return f(0.5 * float(x) * (1.0 + math.erf(float(x) * math.sqrt(0.5))))
    return f(f(f(0.5) * x) * f(f(1.0) + f(math.erf(float(f(x * H))))))


def table(s_in, z_in, s_out, z_out, approximate, variant):
    inv = f(f(1.0) / s_out)
    out = []
    for v in range(-128, 128):
        r = float(f(gelu(f(s_in * f(v - z_in)), approximate, variant) * inv))
        q = math.floor(abs(r) + 0.5) * (1 if r >= 0 else -1) + z_out
        out.append(max(-128, min(127, q)))
    return out


def tie_scales(z_in, z_out, approximate, rng):
    """(s_in, s_out) where one entry of the variant's table differs from
    the float evaluation's, or None for this draw."""
    s_in = f(10 ** rng.uniform(-2.5, -0.5))
    v = int(rng.integers(-128, 128))
    x = f(s_in * f(v - z_in))
    y, y_var = gelu(x, approximate, False), gelu(x, approximate, True)
    if y == y_var or abs(float(y)) < 1e-3:
        return None
    # The entry k + 0.5 steps from the zero point, inside the int8 range.
    room = 127 - z_out if y > 0 else z_out + 128
    if room < 12:
        return None
    k = int(rng.integers(10, min(room, 120)))
    s_out = f(abs(float(y)) / (k + 0.5))
    for _ in range(64):
        if table(s_in, z_in, s_out, z_out, approximate, False) != table(s_in, z_in, s_out, z_out, approximate, True):
            return s_in, s_out
        s_out = np.nextafter(s_out, f(np.inf) if rng.integers(2) else f(0), dtype=np.float32)
    return None


def cases_for(approximate, rng):
    blob = convert(approximate)
    _, s_in0, z_in, s_out0, z_out = reference(blob)
    offsets = []
    for s in (s_in0, s_out0):
        pattern = struct.pack("<f", float(s))
        assert blob.count(pattern) == 1
        offsets.append(blob.index(pattern))

    def run(s_in, s_out):
        blob[offsets[0]:offsets[0] + 4] = struct.pack("<f", float(s_in))
        blob[offsets[1]:offsets[1] + 4] = struct.pack("<f", float(s_out))
        lut, a, za, b, zb = reference(blob)
        assert a == s_in and b == s_out and (za, zb) == (z_in, z_out)
        return lut

    plain = []
    while len(plain) < RANDOM_CASES:
        s_in = f(10 ** rng.uniform(-3.5, 0))
        s_out = f(s_in * f(10 ** rng.uniform(-0.6, 0.4)))
        lut = run(s_in, s_out)
        assert lut == table(s_in, z_in, s_out, z_out, approximate, False)
        plain.append((s_in, z_in, s_out, z_out, lut))
    variant = []
    for _ in range(20000):
        found = tie_scales(z_in, z_out, approximate, rng)
        if found is None:
            continue
        s_in, s_out = found
        lut = run(s_in, s_out)
        if lut == table(s_in, z_in, s_out, z_out, approximate, False) != table(s_in, z_in, s_out, z_out,
                                                                                 approximate, True):
            variant.append((s_in, z_in, s_out, z_out, lut))
            if len(variant) == VARIANT_CASES:
                break
    assert len(variant) == VARIANT_CASES, f"found {len(variant)} separating cases"
    return plain + variant, len(variant)


def main(path):
    rng = np.random.default_rng(23)
    license = [line[2:] if line.startswith("# ") else line[1:] for line in LICENSE.strip().splitlines()]
    out = ["/**"] + ["* " + line if line else "*" for line in license] + ["*/", "",
           "// Generated by gen_qgelu_golden.py from TensorFlow Lite's int8 GELU kernel",
           f"// (TensorFlow {tf.__version__}). Do not edit.", "", "#pragma once", "",
           "#include <cstddef>", "#include <cstdint>", "", "namespace qgelu_golden", "{",
           "    struct Case", "    {", "        uint32_t inputScaleBits;", "        int32_t inputZeroPoint;",
           "        uint32_t outputScaleBits;", "        int32_t outputZeroPoint;", "        bool approximate;",
           "        bool separatesVariant;", "        int8_t table[256];", "    };", "",
           "    // separatesVariant: a table computed with x + 0.044715 x^3 fused into one",
           "    // multiply-add (approximate) or in double (exact) differs from this one.",
           "    const Case kCases[] = {"]
    total = 0
    for approximate in (False, True):
        cases, n_variant = cases_for(approximate, rng)
        for k, (s_in, z_in, s_out, z_out, lut) in enumerate(cases):
            sep = k >= len(cases) - n_variant
            out.append(f"        // {'approximate' if approximate else 'exact'}, input scale {float(s_in)!r}, "
                       f"output scale {float(s_out)!r}")
            out.append(f"        {{0x{int(s_in.view(np.uint32)):08X}u, {z_in}, 0x{int(s_out.view(np.uint32)):08X}u, "
                       f"{z_out}, {'true' if approximate else 'false'}, {'true' if sep else 'false'}, {{")
            vals = [str(v) for v in lut]
            for start in range(0, 256, 16):
                out.append("            " + ", ".join(vals[start:start + 16]) + ",")
            out.append("        }},")
            total += 1
        print(f"{'approximate' if approximate else 'exact'}: {len(cases)} cases, {n_variant} separating")
    out += ["    };", "", f"    constexpr std::size_t kCaseCount = {total};", "}"]
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
