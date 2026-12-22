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

"""Golden outputs for qSigmoidInt16, qTanhInt16 and QSoftmaxInt16 with
QSoftmaxInt16MicroTables, from TensorFlow Lite for Microcontrollers itself.

Converts single-op Keras models (sigmoid, tanh, softmax) with TFLite's 16x8
scheme (EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8, int16
input and output), runs them in TFLM's Python interpreter, and writes
qint16_micro_golden.hpp: for each case the input's float32 scale, int16
inputs and TFLM's int16 outputs. The calibration sets each input scale: a
largest magnitude of 32767 * 2^-k gives the power-of-two scale 2^-k, which
takes TFLM's exact form for a power of two; the other cases take its general
rescaling.

Needs tensorflow and tflite-micro in a venv, never the system Python; not run
in CI (apps/import_tflite/requirements.txt lists both):

    python gen_qint16_micro_golden.py qint16_micro_golden.hpp
"""

import itertools
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from tflite_micro.python.tflite_micro import runtime as tflm_runtime  # noqa: E402

with open(__file__) as _source:
    LICENSE = "".join(itertools.takewhile(lambda line: line.startswith("#"), _source))

# (op, largest calibration magnitude): 32767 * 2^-12 and 2^-11 are the
# power-of-two scales TFLM's LOGISTIC (shift 0) and TANH (shifts 0 and 1)
# keep exact; 2^-13 is a power of two outside that range; the rest are general.
ACTIVATION_CASES = (
    ("sigmoid", 32767.0 / 4096.0), ("sigmoid", 3.0), ("sigmoid", 11.5), ("sigmoid", 32767.0 / 8192.0),
    ("tanh", 32767.0 / 4096.0), ("tanh", 32767.0 / 2048.0), ("tanh", 2.5), ("tanh", 9.0),
)
SOFTMAX_CASES = ((10, 6.0, 64), (37, 3.0, 64), (5, 1.5, 64))


def convert(model, shape, peak, rng):
    def representative():
        # The calibration's extreme sets the symmetric int16 scale, peak / 32767.
        yield [np.full((1,) + shape, peak, dtype=np.float32)]
        for _ in range(16):
            yield [np.clip(rng.normal(0, peak / 3, (1,) + shape), -peak, peak).astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
    conv.inference_input_type = tf.int16
    conv.inference_output_type = tf.int16
    return conv.convert()


def run(blob, x):
    it = tflm_runtime.Interpreter.from_bytes(blob)
    it.set_input(x, 0)
    it.invoke()
    return np.array(it.get_output(0)).reshape(-1)


def input_scale(blob):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    ops = [o["op_name"] for o in it._get_ops_details()]
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = i_d["quantization"]
    assert zp == 0 and o_d["quantization"] == (1.0 / 32768.0, 0), (i_d["quantization"], o_d["quantization"])
    return ops, np.float32(scale)


def activation_case(kind, peak, rng):
    n = 64
    inp = tf.keras.Input(shape=(n,))
    fn = tf.keras.activations.sigmoid if kind == "sigmoid" else tf.keras.activations.tanh
    blob = convert(tf.keras.Model(inp, tf.keras.layers.Activation(fn)(inp)), (n,), peak, rng)
    ops, scale = input_scale(blob)
    assert ops == ["LOGISTIC" if kind == "sigmoid" else "TANH"], ops
    # Every 127th int16 value, both extremes and their neighbours, and the
    # values around zero.
    xs = sorted(set(range(-32768, 32768, 127)) | {-32768, -32767, -1, 0, 1, 32766, 32767}
                | set(range(-40, 41)))
    xs += [0] * (-len(xs) % n)
    x = np.array(xs, dtype=np.int16)
    y = np.concatenate([run(blob, x[k:k + n].reshape(1, n)) for k in range(0, len(x), n)])
    return scale, x, y


def softmax_case(features, spread, rows, rng):
    """Random rows, and rows on which TFLM and TensorFlow Lite (whose
    reciprocal table differs from TFLM's in two entries) disagree, so the
    golden tells the two table sets apart."""
    inp = tf.keras.Input(shape=(features,))
    blob = convert(tf.keras.Model(inp, tf.keras.layers.Softmax()(inp * 1.0)), (features,), spread * 4, rng)
    ops, scale = input_scale(blob)
    assert ops == ["SOFTMAX"], ops
    micro = tflm_runtime.Interpreter.from_bytes(blob)
    lite = tf.lite.Interpreter(model_content=blob,
                               experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    lite.allocate_tensors()
    i_d, o_d = lite.get_input_details()[0], lite.get_output_details()[0]
    random_rows, differing = [], []
    for k in range(20000):
        x = rng.integers(-32768, 32768, features).astype(np.int16)
        if k % 2:
            x = (x // (1 + k % 13)).astype(np.int16)
        micro.set_input(x.reshape(1, features), 0)
        micro.invoke()
        y = np.array(micro.get_output(0)).reshape(-1)
        lite.set_tensor(i_d["index"], x.reshape(1, features))
        lite.invoke()
        if not np.array_equal(y, lite.get_tensor(o_d["index"]).reshape(-1)) and len(differing) < 8:
            differing.append((x, y))
        elif len(random_rows) < rows - 8:
            random_rows.append((x, y))
        if len(differing) == 8 and len(random_rows) == rows - 8:
            break
    assert differing, f"no row of {features} features reached the differing reciprocal entries"
    chosen = random_rows + differing
    return scale, np.concatenate([x for x, _ in chosen]), np.concatenate([y for _, y in chosen])


def emit(out, name, scale, x, y):
    out.append(f"    // input scale {float(scale)!r}")
    out.append(f"    constexpr uint32_t {name}ScaleBits = 0x{int(scale.view(np.uint32)):08X}u;")
    for kind, values in (("Input", x), ("Output", y)):
        out.append(f"    constexpr int16_t {name}{kind}[{len(values)}] = {{")
        vals = [str(int(v)) for v in values]
        for start in range(0, len(vals), 16):
            out.append("        " + ", ".join(vals[start:start + 16]) + ",")
        out.append("    };")


def main(path):
    rng = np.random.default_rng(11)
    license = [line[2:] if line.startswith("# ") else line[1:] for line in LICENSE.strip().splitlines()]
    out = ["/**"] + ["* " + line if line else "*" for line in license] + ["*/", "",
           "// Generated by gen_qint16_micro_golden.py from TFLite Micro's int16 LOGISTIC, TANH and",
           f"// SOFTMAX (TensorFlow {tf.__version__}). Do not edit.", "", "#pragma once", "",
           "#include <cstddef>", "#include <cstdint>", "", "namespace qint16_micro_golden", "{"]
    for n, (kind, peak) in enumerate(ACTIVATION_CASES):
        scale, x, y = activation_case(kind, peak, rng)
        name = f"k{'Sigmoid' if kind == 'sigmoid' else 'Tanh'}{n}"
        out.append(f"    // {kind}, calibrated to +/-{peak!r}")
        emit(out, name, scale, x, y)
        print(f"{name}: scale {float(scale)!r}, {len(x)} inputs")
    for n, (features, spread, rows) in enumerate(SOFTMAX_CASES):
        scale, x, y = softmax_case(features, spread, rows, rng)
        name = f"kSoftmax{n}"
        out.append(f"    // softmax over {features} features, {rows} rows")
        out.append(f"    constexpr std::size_t {name}Features = {features};")
        emit(out, name, scale, x, y)
        print(f"{name}: scale {float(scale)!r}, {rows} rows of {features}")
    out.append("}")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
