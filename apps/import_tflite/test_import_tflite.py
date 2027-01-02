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

Tests for the TFLite importer. Needs a Python with numpy, tensorflow and
tflite-micro (TFLM's Python interpreter), and a host g++; use a venv, never
the system Python:

    make test PY=<python with numpy, tensorflow, tflite-micro>

Every case is judged against TensorFlow Lite for Microcontrollers itself:

  * the flatbuffer reader returns what TensorFlow's generated schema reader
    returns, field by field, for every tensor and operator of every model;
  * the LOGISTIC and TANH tables and the MEAN requantizer equal TFLM's output
    for every int8 input, over many calibrations;
  * whole models (Keras, converted with full-integer int8 quantization) are
    imported, generated as model.hpp, compiled freestanding (FLOAT=0, STD=0)
    and run on random int8 inputs; every output must equal TFLM's, bit for
    bit, and running the model one forwardLayer() at a time must give the
    same outputs;
  * streaming models (step(), one frame per call) are fed frame sequences;
    every output must equal forward()'s over the window ending at that frame
    and TFLM's, and must not depend on the state before reset().

The models are chosen so a wrong mapping cannot pass: SAME padding with an
even kernel and a stride (catches the pad split), a non-square kernel with
unequal strides (catches KH/KW and stride order), a depthwise convolution
(catches the [1][KH][KW][C] -> [C][KH][KW] transpose), fused RELU and RELU6
(catch a missing clamp), a residual ADD, a Flatten into a dense layer (catches
a wrong flattening order), and a softmax and a sigmoid at the output.
"""

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import tflite_flatbuffer as fb  # noqa: E402
import tinymind_import_tflite as tt  # noqa: E402

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema
    from tflite_micro.python.tflite_micro import runtime as tflm_runtime
    HAVE_STACK = True
except ImportError:  # pragma: no cover - exercised only without the deps
    HAVE_STACK = False

try:
    # TFLiteConverter fuses a Keras 2 LSTM into UNIDIRECTIONAL_SEQUENCE_LSTM;
    # a Keras 3 one becomes a WHILE loop, whose int8 calibration crashes in
    # TensorFlow 2.21.
    import tf_keras
    HAVE_TF_KERAS = HAVE_STACK
except ImportError:  # pragma: no cover - exercised only without the dep
    HAVE_TF_KERAS = False

GXX = shutil.which("g++")

# How the installed TFLite Micro rounds: builds from 2026-12-16 on round their
# int32 rescaling once (tflite-micro #3933), and the generated models are then
# compiled with tinymind's single rounding.
TFLM_FIRST_SINGLE = 20261216


def tflm_rounds_once():
    """From the package's version, 0.dev<yyyymmddhhmmss>."""
    digits = re.fullmatch(r"0\.dev(\d{8})\d*", importlib.metadata.version("tflite-micro"))
    if digits is None:
        raise RuntimeError("cannot tell from its version how this tflite-micro rounds")
    return int(digits[1]) >= TFLM_FIRST_SINGLE


SINGLE = HAVE_STACK and tflm_rounds_once()
ROUNDING_FLAG = f"-DTINYMIND_SINGLE_ROUNDING={int(SINGLE)}"


# TensorFlow Lite's own kernels round twice (as of TensorFlow 2.22.1).
DOUBLE_FLAG = "-DTINYMIND_SINGLE_ROUNDING=0"


def rounded_lut(layer):
    """The table a build with ROUNDING_FLAG uses."""
    return layer.lut_single if SINGLE and layer.lut_single is not None else layer.lut


def rescale(x, multiplier, shift):
    """MultiplyByQuantizedMultiplier as the installed TFLite Micro rounds."""
    return tt.multiply_by_quantized_multiplier(x, multiplier, shift, SINGLE)


# ----------------------------------------------------------------------------
# Model building and the TFLM reference.
# ----------------------------------------------------------------------------


def randomize(model, seed):
    """Random weights and nonzero biases: an untrained Keras layer's zero
    bias is dropped by the converter, which would leave the bias path
    untested."""
    rng = np.random.default_rng(1000 + seed)
    for layer in model.layers:
        ws = layer.get_weights()
        if ws:
            layer.set_weights([(rng.standard_normal(w.shape) * (0.3 if w.ndim == 1 else 0.5)).astype(w.dtype)
                               for w in ws])
    return model


def convert(model, seed=0, input_spread=1.0, int_io=True, calib=96, sixteen=False, int32_bias=False,
            per_tensor=False):
    """Full-integer int8 conversion with a random representative set; with
    sixteen, TFLite's 16x8 scheme (int16 activations, int8 weights, int64
    biases, or int32 ones with int32_bias); with per_tensor, one weight
    scale per tensor instead of one per output channel."""
    randomize(model, seed)
    rng = np.random.default_rng(seed)
    shape = tuple(model.input_shape[1:])

    def representative():
        for _ in range(calib):
            yield [(input_spread * rng.standard_normal((1,) + shape)).astype(np.float32)]

    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = representative
    if per_tensor:
        c._experimental_disable_per_channel = True
    if sixteen:
        c.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        if int32_bias:
            c._experimental_full_integer_quantization_bias_type = tf.int32
    else:
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if int_io:
        c.inference_input_type = tf.int16 if sixteen else tf.int8
        c.inference_output_type = tf.int16 if sixteen else tf.int8
    return c.convert()


def activation_dtype(m):
    """The numpy type of a model's activations (int8, or int16 for 16x8)."""
    t = m.tensors[m.inputs[0]]
    if t.type == fb.FLOAT32:
        t = m.tensors[m.operators[0].outputs[0]]
    return np.int16 if t.type == fb.INT16 else np.int8


def tflm_run(blob, x):
    it = tflm_runtime.Interpreter.from_bytes(blob)
    it.set_input(x, 0)
    it.invoke()
    return np.array(it.get_output(0))


def tflm_int8_outputs(blob, q_inputs, float_io):
    """TFLM's int8 outputs for int8 inputs; for a float-I/O model the input is
    dequantized exactly (so QUANTIZE returns it) and the output requantized
    exactly (so DEQUANTIZE is undone)."""
    m = fb.read_tflite(blob)
    dtype = activation_dtype(m)
    outs = []
    if float_io:
        qi = m.tensors[m.operators[0].outputs[0]]
        qo = m.tensors[m.operators[-1].inputs[0]]
    for q in q_inputs:
        if float_io:
            x = ((q.astype(np.float32) - qi.zero_points[0]) * np.float32(qi.scales[0])).astype(np.float32)
            y = tflm_run(blob, x.reshape(qi.shape))
            outs.append(np.rint(y / np.float32(qo.scales[0])).astype(np.int64).reshape(-1) + qo.zero_points[0])
        else:
            shape = m.tensors[m.inputs[0]].shape
            outs.append(tflm_run(blob, q.reshape(shape).astype(dtype)).astype(np.int64).reshape(-1))
    return np.array(outs)


def tflite_reference_int8_outputs(blob, q_inputs, kernels=None):
    """TensorFlow Lite's own reference kernels (tf.lite.Interpreter with
    BUILTIN_REF) on int8 inputs. For a dilated convolution, which the
    converter lowers to SPACE_TO_BATCH_ND -> CONV_2D -> BATCH_TO_SPACE_ND
    with a batch of 1 declared on the blocked tensors, TFLM runs the static
    shapes and convolves one block of the four; TensorFlow Lite resizes the
    tensors and computes the dilated convolution, as tinymind does.
    kernels: another of its OpResolverTypes."""
    it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=(
        kernels or tf.lite.experimental.OpResolverType.BUILTIN_REF))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    outs = []
    for q in q_inputs:
        it.set_tensor(inp["index"], q.reshape(inp["shape"]).astype(np.int8))
        it.invoke()
        outs.append(it.get_tensor(out["index"]).astype(np.int64).reshape(-1))
    return np.array(outs)


MODEL_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

namespace
{
    // Checks that forward() calls the hook once per layer, in order, with
    // the layer's output size.
    struct OrderHook
    {
        std::size_t next = 0;
        bool ok = true;
        void before(std::size_t layer)
        {
            ok = ok && layer == next;
        }
        void after(std::size_t layer, const @NS@::ModelActivationType* out, std::size_t size)
        {
            ok = ok && layer == next && out != nullptr && size == @NS@::kModelLayerOutputSize[layer];
            ++next;
        }
    };
}

int main()
{
    typedef @NS@::ModelActivationType T;
    static T input[@NS@::kModelInputSize];
    static T input_copy[@NS@::kModelInputSize];
    static T output[@NS@::kModelOutputSize];
    static T output_layers[@NS@::kModelOutputSize];
    alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize : 1];
    for (;;)
    {
        // Garbage in the arena: the model must not read a byte it did not write.
        std::memset(arena, 0x5A, sizeof(arena));
        for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) { return 0; }
            input[i] = static_cast<T>(v);
        }
        OrderHook hook;
        @NS@::forward(input, output, arena, hook);
        if (!hook.ok || hook.next != @NS@::kModelLayerCount)
        {
            std::printf("hook called out of order\n");
            return 1;
        }
        // One layer at a time, over fresh garbage, gives forward()'s output;
        // the input is overwritten once its last reader has run.
        std::memcpy(input_copy, input, sizeof(input));
        std::memset(arena, 0xA5, sizeof(arena));
        for (std::size_t layer = 0; layer < @NS@::kModelLayerCount; ++layer)
        {
            @NS@::forwardLayer(layer, input_copy, output_layers, arena);
            if (layer == @NS@::kModelInputLastReader)
            {
                std::memset(input_copy, 0x3C, sizeof(input_copy));
            }
        }
        if (std::memcmp(output, output_layers, sizeof(output)) != 0)
        {
            std::printf("forwardLayer differs from forward\n");
            return 1;
        }
        for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
        {
            std::printf("%d ", static_cast<int>(output[i]));
        }
        std::printf("\n");
    }
}
"""


def build_model(blob, workdir, tag, edit=None, rounding=ROUNDING_FLAG, stderr=None, **kwargs):
    path = os.path.join(workdir, f"{tag}.tflite")
    with open(path, "wb") as f:
        f.write(blob)
    weights = os.path.join(workdir, f"{tag}_weights.hpp")
    header = os.path.join(workdir, f"{tag}_model.hpp")
    if edit is None:
        layers, gen = tt.import_tflite_model_with_code(path, weights, header, tag, **kwargs)
    else:
        layers = tt.import_tflite_model(path, weights, tag)
        edit(layers)
        gen = tt.cg.emit_model_header(header, tag, layers, os.path.basename(weights), generator=tt.GENERATOR,
                                      **kwargs)
    src = os.path.join(workdir, f"{tag}_driver.cpp")
    driver = MODEL_DRIVER.replace("@HEADER@", os.path.basename(header)).replace("@NS@", tag)
    if gen.row_stream:
        # The outputs inside a row-streamed stage never exist in full.
        check = f"out != nullptr && size == {tag}::kModelLayerOutputSize[layer]"
        assert driver.count(check) == 1
        driver = driver.replace(check, f"(layer + 1 < {tag}::kModelRowStreamLayers ? out == nullptr && size == 0 "
                                       f": {check})")
    if gen.blob is not None:
        # Blob mode: bind the generated blob first, and pass its params.
        data = ", ".join(str(b) for b in gen.blob.data)
        driver = driver.replace("int main()\n{\n",
                                f"static const uint8_t kBlob[] = {{{data}}};\n\nint main()\n{{\n"
                                f"    static {tag}::ModelParams params;\n"
                                f"    if ({tag}::bindWeights(kBlob, sizeof(kBlob), params) != "
                                "tinymind::WeightBlobStatus::Ok) { return 3; }\n", 1)
        driver = driver.replace(f"{tag}::forward(input,", f"{tag}::forward(params, input,")
        driver = driver.replace(f"{tag}::forwardLayer(layer, input_copy,", f"{tag}::forwardLayer(layer, params, input_copy,")
    with open(src, "w") as f:
        f.write(driver)
    exe = os.path.join(workdir, f"{tag}_driver")
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", rounding, "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + os.path.join(REPO, "include"), "-I" + workdir, src, "-o", exe], check=True, stderr=stderr)
    return exe, layers, gen


STREAM_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "@WHOLE@"
#include "@STREAM@"

// Reads frames, one per line. After each frame prints the streamed output
// and, once kModelReceptiveFrames frames have arrived, the newest frame of
// the whole-window model's output for the window ending at that frame; then
// whether the per-layer hook was called in order.
namespace
{
    struct CountingHook
    {
        std::size_t calls = 0;
        std::size_t next = 0;
        bool ordered = true;
        void before(std::size_t layer)
        {
            ordered = ordered && layer == next;
        }
        void after(std::size_t layer, const int8_t* out, std::size_t size)
        {
            ordered = ordered && layer == next && out != nullptr &&
                      size == @NS@::stream::kModelLayerOutputSize[layer];
            ++next;
            ++calls;
        }
    };
}

int main(int argc, char** argv)
{
    namespace S = @NS@::stream;
    namespace W = @NS@;
    static_assert(S::kModelInputSize * S::kModelWindowFrames == W::kModelInputSize, "frame size");
    static int8_t window[W::kModelInputSize];
    // Frames before the first one stay garbage: the newest output frame must
    // not depend on them once kModelReceptiveFrames frames have arrived.
    std::memset(window, 0x33, sizeof(window));
    static int8_t frame[S::kModelInputSize];
    static int8_t out_stream[S::kModelOutputSize];
    static int8_t out_whole[W::kModelOutputSize];
    alignas(S::kModelStateAlignment) static int8_t state[S::kModelStateSize > 0 ? S::kModelStateSize : 1];
    alignas(S::kModelArenaAlignment) static int8_t arena_s[S::kModelArenaSize > 0 ? S::kModelArenaSize : 1];
    alignas(W::kModelArenaAlignment) static int8_t arena_w[W::kModelArenaSize > 0 ? W::kModelArenaSize : 1];
    // Whatever the state held before, reset() must leave every byte a step
    // reads defined: the streamed outputs, warm-up included, may not depend
    // on this fill.
    std::memset(state, argc > 1 ? std::atoi(argv[1]) : 0x11, sizeof(state));
    S::reset(state);
    std::size_t t = 0;
    for (;; ++t)
    {
        for (std::size_t i = 0; i < S::kModelInputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) { return 0; }
            frame[i] = static_cast<int8_t>(v);
        }
        std::memmove(window, window + S::kModelInputSize, W::kModelInputSize - S::kModelInputSize);
        std::memcpy(window + W::kModelInputSize - S::kModelInputSize, frame, S::kModelInputSize);
        // Garbage in the arena: a step must not depend on scratch from the last one.
        std::memset(arena_s, 0x5A + static_cast<int>(t & 7), sizeof(arena_s));
        CountingHook hook;
        S::step(frame, out_stream, state, arena_s, hook);
        std::printf("S");
        for (std::size_t i = 0; i < S::kModelOutputSize; ++i)
        {
            std::printf(" %d", static_cast<int>(out_stream[i]));
        }
        if (t + 1 >= S::kModelReceptiveFrames)
        {
            W::forward(window, out_whole, arena_w);
            std::printf(" W");
            for (std::size_t i = W::kModelOutputSize - S::kModelOutputSize; i < W::kModelOutputSize; ++i)
            {
                std::printf(" %d", static_cast<int>(out_whole[i]));
            }
        }
        std::printf(" H %d\n", hook.ordered && hook.calls == S::kModelLayerCount ? 1 : 0);
    }
}
"""


def build_stream(blob, workdir, tag):
    """Whole-window and streaming headers over one weights header, and a
    driver that runs both on one frame sequence."""
    path = os.path.join(workdir, f"{tag}.tflite")
    with open(path, "wb") as f:
        f.write(blob)
    weights = os.path.join(workdir, f"{tag}_weights.hpp")
    whole = os.path.join(workdir, f"{tag}_model.hpp")
    streamed = os.path.join(workdir, f"{tag}_stream.hpp")
    layers, gen_w = tt.import_tflite_model_with_code(path, weights, whole, tag)
    gen_s = tt.cg.emit_model_header(streamed, tag, layers, os.path.basename(weights), generator=tt.GENERATOR,
                                    nested_namespace="stream", streaming=True)
    src = os.path.join(workdir, f"{tag}_stream_driver.cpp")
    with open(src, "w") as f:
        f.write(STREAM_DRIVER.replace("@WHOLE@", os.path.basename(whole))
                .replace("@STREAM@", os.path.basename(streamed)).replace("@NS@", tag))
    exe = os.path.join(workdir, f"{tag}_stream_driver")
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + workdir, src, "-o", exe], check=True)
    return exe, gen_w, gen_s


def run_stream(exe, frames, fill=0x11):
    """Returns (streamed outputs per frame, whole-window outputs per frame
    from the receptive_frames-th frame on, hook record per frame). fill is
    the byte the state holds before reset()."""
    stdin = "".join(" ".join(str(int(v)) for v in f.reshape(-1)) + "\n" for f in frames)
    out = subprocess.run([exe, str(fill)], input=stdin, capture_output=True, text=True, check=True).stdout
    streamed, whole, hooks = [], [], []
    for row in out.strip().split("\n"):
        head, _, hook = row.partition(" H ")
        hooks.append(int(hook))
        s, _, w = head[2:].partition(" W ")
        streamed.append([int(v) for v in s.split()])
        if w:
            whole.append([int(v) for v in w.split()])
    return np.array(streamed), np.array(whole), hooks


STATE_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

// A model with a state (SVDF) runs one frame per forward(), keeping its
// state between calls; forwardLayer() over a second state must agree, and
// reset() must start a new stream (the first frame again gives the first
// output, printed last after "R").
int main()
{
    typedef @NS@::ModelActivationType T;
    static T input[@NS@::kModelInputSize];
    static T first[@NS@::kModelInputSize];
    static T output[@NS@::kModelOutputSize];
    static T output_layers[@NS@::kModelOutputSize];
    static @NS@::ModelState state;
    static @NS@::ModelState state_layers;
    alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize : 1];
    // Garbage in the states: reset() must write every byte the model reads.
    std::memset(&state, 0x5A, sizeof(state));
    std::memset(&state_layers, 0xA5, sizeof(state_layers));
    @NS@::reset(@P@state);
    @NS@::reset(@P@state_layers);
    bool have_first = false;
    for (;;)
    {
        std::memset(arena, 0x5A, sizeof(arena));
        for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1)
            {
                if (!have_first) { return 2; }
                @NS@::reset(@P@state);
                @NS@::forward(@P@first, output, state, arena);
                std::printf("R");
                for (std::size_t j = 0; j < @NS@::kModelOutputSize; ++j)
                {
                    std::printf(" %d", static_cast<int>(output[j]));
                }
                std::printf("\n");
                return 0;
            }
            input[i] = static_cast<T>(v);
        }
        if (!have_first)
        {
            std::memcpy(first, input, sizeof(input));
            have_first = true;
        }
        @NS@::forward(@P@input, output, state, arena);
        std::memset(arena, 0xA5, sizeof(arena));
        for (std::size_t layer = 0; layer < @NS@::kModelLayerCount; ++layer)
        {
            @NS@::forwardLayer(layer, @P@input, output_layers, state_layers, arena);
        }
        if (std::memcmp(output, output_layers, sizeof(output)) != 0)
        {
            std::printf("forwardLayer differs from forward\n");
            return 1;
        }
        for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
        {
            std::printf("%d ", static_cast<int>(output[i]));
        }
        std::printf("\n");
    }
}
"""


def build_state_model(blob, workdir, tag, **kwargs):
    """Generate and compile a model with a state (see STATE_DRIVER)."""
    path = os.path.join(workdir, f"{tag}.tflite")
    with open(path, "wb") as f:
        f.write(blob)
    header = os.path.join(workdir, f"{tag}_model.hpp")
    layers, gen = tt.import_tflite_model_with_code(path, os.path.join(workdir, f"{tag}_weights.hpp"), header,
                                                   tag, **kwargs)
    driver = STATE_DRIVER.replace("@HEADER@", os.path.basename(header)).replace("@NS@", tag)
    if gen.blob is not None:
        data = ", ".join(str(b) for b in gen.blob.data)
        driver = driver.replace("int main()\n{\n",
                                f"static const uint8_t kBlob[] = {{{data}}};\n\nint main()\n{{\n"
                                f"    static {tag}::ModelParams params;\n"
                                f"    if ({tag}::bindWeights(kBlob, sizeof(kBlob), params) != "
                                "tinymind::WeightBlobStatus::Ok) { return 3; }\n", 1)
        driver = driver.replace("forwardLayer(layer, @P@", "forwardLayer(layer, params, ").replace("@P@", "params, ")
    else:
        driver = driver.replace("@P@", "")
    src = os.path.join(workdir, f"{tag}_driver.cpp")
    with open(src, "w") as f:
        f.write(driver)
    exe = os.path.join(workdir, f"{tag}_driver")
    subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    "-I" + workdir, src, "-o", exe], check=True)
    return exe, layers, gen


def run_state(exe, frames):
    """The outputs for a stream of frames, and the output after reset() for
    the first frame again."""
    text = "\n".join(" ".join(str(int(v)) for v in f.reshape(-1)) for f in frames) + "\n"
    lines = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    assert lines[-1].startswith("R"), lines[-1]
    return np.array([[int(v) for v in l.split()] for l in lines[:-1]]), [int(v) for v in lines[-1].split()[1:]]


def tflm_stream(blob, frames):
    """TFLM's outputs for a stream of frames through one interpreter, whose
    variable tensors carry the state from one Invoke() to the next."""
    it = tflm_runtime.Interpreter.from_bytes(blob)
    shape = fb.read_tflite(blob).tensors[fb.read_tflite(blob).inputs[0]].shape
    outs = []
    for f in frames:
        it.set_input(f.reshape(shape).astype(np.int8), 0)
        it.invoke()
        outs.append(np.array(it.get_output(0)).astype(np.int64).reshape(-1))
    return np.array(outs)


def stream_reference(layers, frames, wraps):
    """The outputs of a chain of SVDF and Dense layers for a stream of frames,
    in Python integers. With wraps, an SVDF's history entry that does not fit
    int8 and a time sum that does not fit int32 wrap, as in TFLM; without,
    they take the nearest value that fits, as in QSVDF."""
    x = np.array([np.asarray(f, dtype=np.int64).reshape(-1) for f in frames])
    for layer in layers:
        if layer.op_type == "SVDF":
            x = svdf_reference(layer, x, wraps)
            continue
        sums = (x - layer.input_zp) @ np.asarray(layer.weight, dtype=np.int64).reshape(-1, x.shape[1]).T
        if layer.bias is not None:
            sums = sums + np.asarray(layer.bias, dtype=np.int64)
        many = len(layer.multipliers) > 1
        x = np.array([[min(layer.act_max, max(layer.act_min, layer.output_zp + rescale(
            int(v), layer.multipliers[o * many], -layer.shifts[o * many]))) for o, v in enumerate(row)] for row in sums])
    return x


def svdf_reference(layer, frames, wraps):
    """One SVDF layer's part of stream_reference."""
    g = layer.geometry
    lim = 1 << (g["StateBits"] - 1)
    zp = g["StateZeroPoint"] if g["StateBits"] == 8 else 0
    filters, memory = g["NumUnits"] * g["Rank"], g["MemorySize"]
    wf = np.asarray(layer.weight, dtype=np.int64).reshape(filters, -1)
    wt = np.asarray(layer.time_weight, dtype=np.int64).reshape(filters, memory)

    def fit(v, half):
        return (v + half) % (2 * half) - half if wraps else min(half - 1, max(-half, v))

    state = np.full((filters, memory), zp, dtype=np.int64)
    outs = []
    for x in frames:
        state[:, :-1] = state[:, 1:].copy()
        for f, total in enumerate(wf @ (np.asarray(x, dtype=np.int64).reshape(-1) - layer.input_zp)):
            v = rescale(int(total), g["FeatureMultiplier"], -g["FeatureShift"])
            state[f, -1] = fit(zp + min(lim - 1, max(-lim, v)), lim)
        sums = (wt * (state - zp)).sum(axis=1).reshape(g["NumUnits"], -1).sum(axis=1) + np.asarray(layer.bias, np.int64)
        outs.append([min(127, max(-128, layer.output_zp + rescale(
            fit(int(t), 1 << 31), layer.multipliers[0], -layer.shifts[0]))) for t in sums])
    return np.array(outs)


def run_exe(exe, q_inputs):
    stdin = "".join(" ".join(str(int(v)) for v in q.reshape(-1)) + "\n" for q in q_inputs)
    out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
    return np.array([[int(v) for v in row.split()] for row in out.strip().split("\n")])


def random_inputs(blob, n, seed):
    """Uniform inputs over the activation type and inputs drawn from the
    calibration's spread."""
    m = fb.read_tflite(blob)
    t = m.tensors[m.inputs[0]]
    if t.type == fb.FLOAT32:
        t = m.tensors[m.operators[0].outputs[0]]
    info = np.iinfo(activation_dtype(m))
    rng = np.random.default_rng(seed)
    size = int(np.prod(t.shape))
    qs = []
    for i in range(n):
        if i % 2:
            q = np.rint(rng.standard_normal(size) / t.scales[0]) + t.zero_points[0]
        else:
            q = rng.integers(info.min, info.max + 1, size=size)
        qs.append(np.clip(q, info.min, info.max).astype(np.int64))
    return qs


# ----------------------------------------------------------------------------
# Keras models.
# ----------------------------------------------------------------------------


def residual_cnn():
    L = tf.keras.layers
    # 11 rows at stride 2 and 10 columns at stride 1 with a 4x4 kernel: both
    # SAME splits are uneven (1 before, 2 after), so a swapped split shows.
    x = L.Input((11, 10, 3))
    y = L.Conv2D(8, (4, 4), strides=(2, 1), padding="same", activation="relu")(x)
    z = L.DepthwiseConv2D(3, padding="same", activation="relu6")(y)
    z = L.Conv2D(8, 1)(z)
    y = L.Add()([y, z])
    y = L.MaxPooling2D(2)(y)
    y = L.AveragePooling2D((1, 2), strides=(1, 1))(y)
    y = L.Flatten()(y)
    y = L.Dense(16, activation="relu")(y)
    y = L.Dense(5)(y)
    y = L.Softmax()(y)
    return tf.keras.Model(x, y)


def fomo_net():
    L = tf.keras.layers
    # FOMO's shape: a stride-4 map of per-cell class scores (4 rows of 3
    # cells, background and three classes), a softmax over each cell's.
    x = L.Input((16, 12, 1))
    y = L.Conv2D(8, 3, strides=2, padding="same", activation="relu")(x)
    y = L.Conv2D(16, 3, strides=2, padding="same", activation="relu")(y)
    y = L.Conv2D(4, 1)(y)
    y = L.Softmax()(y)
    return tf.keras.Model(x, y)


FOMO_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "@HEADER@"

// argv: threshold, minimum cells, diagonals. Reads one model output per
// line and prints its detections: y x cells class score, then a newline.
int main(int argc, char** argv)
{
    typedef @NS@::ModelFomoDecoder D;
    static_assert(D::Cells * D::Classes == @NS@::kModelOutputSize, "grid");
    if (argc < 4) { return 2; }
    const D decoder = {static_cast<int8_t>(std::atoi(argv[1])), static_cast<uint16_t>(std::atoi(argv[2])),
                       std::atoi(argv[3]) != 0};
    static D::Workspace workspace;
    static int8_t scores[@NS@::kModelOutputSize];
    tinymind::QFomoDetection found[D::MaxDetections];
    for (;;)
    {
        for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) { return 0; }
            scores[i] = static_cast<int8_t>(v);
        }
        const std::size_t n = decoder.decode(scores, found, workspace);
        for (std::size_t k = 0; k < n; ++k)
        {
            std::printf("%u %u %u %u %d ", found[k].y, found[k].x, found[k].cells, found[k].classIndex,
                        found[k].score);
        }
        std::printf("\n");
    }
}
"""


def gap_sigmoid():
    L = tf.keras.layers
    x = L.Input((9, 7, 2))
    y = L.Conv2D(6, (3, 5), strides=(2, 1), activation="relu")(x)
    y = L.DepthwiseConv2D((2, 3), strides=(1, 2))(y)
    y = L.GlobalAveragePooling2D()(y)
    y = L.Dense(3, activation="sigmoid")(y)
    return tf.keras.Model(x, y)


def mlp_tanh():
    L = tf.keras.layers
    x = L.Input((16,))
    y = L.Dense(12, activation="tanh")(x)
    y = L.Dense(8, activation="relu")(y)
    y = L.Dense(4)(y)
    return tf.keras.Model(x, y)


def dense_autoencoder():
    L = tf.keras.layers
    x = L.Input((20,))
    y = L.Dense(12, activation="relu")(x)
    y = L.Dense(4, activation="relu")(y)
    y = L.Dense(12, activation="relu")(y)
    y = L.Dense(20)(y)
    return tf.keras.Model(x, y)


def conv_autoencoder():
    L = tf.keras.layers
    x = L.Input((8, 6, 3))
    y = L.Conv2D(6, 3, strides=2, padding="same", activation="relu")(x)
    y = L.Conv2DTranspose(5, 2, strides=2, activation="relu")(y)
    y = L.Conv2D(3, 3, padding="same", activation="sigmoid")(y)
    return tf.keras.Model(x, y)


def global_avgpool_relu():
    L = tf.keras.layers
    x = L.Input((8, 8, 4))
    y = L.Conv2D(4, 3, padding="same")(x)
    y = L.ReLU()(y)
    y = L.AveragePooling2D(8)(y)
    y = L.Reshape((4,))(y)
    y = L.Dense(2)(y)
    return tf.keras.Model(x, y)


def overlap_chain():
    # Convolutions and pools on the row-ordered kernels, each with an input
    # that dies with it: padded and unpadded, strided, max and average pools.
    L = tf.keras.layers
    x = L.Input((16, 12, 4))
    y = L.Conv2D(12, 3, padding="same", activation="relu")(x)
    y = L.AveragePooling2D(3, strides=1, padding="same")(y)
    y = L.Conv2D(12, 3, padding="same")(y)
    y = L.MaxPooling2D(3, strides=1, padding="same")(y)
    y = L.Conv2D(8, 3, strides=2, padding="valid", activation="relu")(y)
    y = L.Flatten()(y)
    y = L.Dense(6)(y)
    return tf.keras.Model(x, y)


def one_row_chain():
    # A convolution and pools with one output row, each over a dying input:
    # the convolution reads four rows, the pools their input's only row.
    # Each must start a whole output row below its input.
    L = tf.keras.layers
    x = L.Input((8, 6, 3))
    y = L.Conv2D(4, 3, padding="same", activation="relu")(x)
    y = L.AveragePooling2D(2)(y)                                   # 4 x 3
    y = L.Conv2D(6, (4, 1))(y)                                     # 1 x 3
    y = L.AveragePooling2D((1, 2), strides=1)(y)                   # 1 x 2, not global
    y = L.MaxPooling2D((1, 2), strides=1)(y)                       # 1 x 1
    return tf.keras.Model(x, L.Dense(5)(L.Flatten()(y)))


def separable_chain():
    # Depthwise-separable blocks, as in the keyword-spotting DS-CNN: padded
    # and strided depthwise layers and widening and narrowing pointwise ones.
    L = tf.keras.layers
    x = L.Input((14, 6, 4))
    y = L.Conv2D(24, 3, padding="same", activation="relu")(x)
    y = L.DepthwiseConv2D(3, padding="same", activation="relu")(y)
    y = L.Conv2D(16, 1, activation="relu")(y)
    y = L.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(y)
    y = L.Conv2D(32, 1, activation="relu")(y)
    y = L.Flatten()(y)
    y = L.Dense(5)(y)
    return tf.keras.Model(x, y)


def one_channel_multiplier():
    # A depthwise convolution with a depth multiplier over a one-channel
    # input, as person_detect starts: TensorFlow Lite keeps it as
    # DEPTHWISE_CONV_2D, but it is a plain convolution.
    L = tf.keras.layers
    x = L.Input((10, 9, 1))
    y = L.DepthwiseConv2D(3, padding="same", depth_multiplier=6, activation="relu")(x)
    y = L.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(y)
    y = L.Conv2D(8, 1, activation="relu")(y)
    return tf.keras.Model(x, L.Dense(5)(L.Flatten()(y)))


def same_pooling():
    """TFLite SAME pooling, every split: 3x3 stride 2 over 9 rows (one row
    before and after) and 11 columns, 2x2 stride 2 over odd sizes (the odd
    row after), and 3x3 stride 1 average pooling, whose border windows
    divide by their own tap count."""
    L = tf.keras.layers
    x = L.Input((9, 11, 3))
    y = L.Conv2D(6, 3, padding="same", activation="relu")(x)
    y = L.MaxPooling2D(3, strides=2, padding="same")(y)
    y = L.AveragePooling2D(3, strides=1, padding="same")(y)
    y = L.Conv2D(5, 1)(y)
    y = L.MaxPooling2D(2, padding="same")(y)
    y = L.AveragePooling2D((2, 3), strides=(2, 2), padding="same")(y)
    y = L.Flatten()(y)
    return tf.keras.Model(x, L.Dense(4)(y))


def mobilenet_v3_block():
    """A MobileNetV3 block and what YOLO-style models add: hard-swish
    (HARD_SWISH), a squeeze-excite gate (MEAN keeping dims, two 1x1
    convolutions, hard_sigmoid, which the converter lowers to a clamped
    convolution and a MUL by a constant, and a broadcast MUL of the
    [1, H, W, C] map by the [1, 1, 1, C] gate), an element-wise MUL, and a
    channel CONCATENATION of three branches."""
    L = tf.keras.layers
    x = L.Input((8, 7, 4))
    y = L.Conv2D(8, 3, padding="same")(x)
    y = L.Activation("hard_swish")(y)
    y = L.DepthwiseConv2D(3, padding="same")(y)
    s = L.GlobalAveragePooling2D(keepdims=True)(y)
    s = L.Conv2D(4, 1, activation="relu")(s)
    s = L.Conv2D(8, 1)(s)
    s = L.Activation("hard_sigmoid")(s)
    y = L.Multiply()([y, s])
    z = L.Conv2D(8, 1)(x)
    w = L.Multiply()([L.Conv2D(5, 1)(x), L.Conv2D(5, 1)(x)])
    y = L.Concatenate()([y, z, w])
    y = L.Conv2D(6, 1)(y)
    y = L.Flatten()(y)
    return tf.keras.Model(x, L.Dense(4)(y))


def broadcast_adds():
    """ADD with a broadcast operand (a map plus its own [1, 1, 1, C] pooled
    vector, the vector first) and with a constant scalar."""
    L = tf.keras.layers
    x = L.Input((7, 6, 4))
    y = L.Conv2D(6, 3, padding="same", activation="relu")(x)
    g = L.GlobalAveragePooling2D(keepdims=True)(y)
    y = L.Add()([g, y])
    # Between a max pool and a ReLU, so the converter cannot fold the
    # constant into a convolution's bias.
    y = L.MaxPooling2D(2)(y)
    y = L.Lambda(lambda t: t + (-0.75))(y)
    y = L.ReLU()(y)
    y = L.Conv2D(5, 1)(y)
    return tf.keras.Model(x, L.Dense(3)(L.Flatten()(y)))


def dilated_grouped():
    """What QConv2DGeneral runs: a dilated 3x3 convolution (SAME), a dilated
    depthwise one (VALID), a grouped 3x3 convolution (2 groups) and a
    depthwise one with depth multiplier 2."""
    L = tf.keras.layers
    x = L.Input((12, 11, 4))
    y = L.Conv2D(8, 3, padding="same", dilation_rate=2, activation="relu")(x)
    y = L.DepthwiseConv2D(3, dilation_rate=(2, 3), activation="relu")(y)
    y = L.Conv2D(6, 3, padding="same", groups=2)(y)
    y = L.DepthwiseConv2D(3, padding="same", depth_multiplier=2, activation="relu")(y)
    return tf.keras.Model(x, L.Dense(4)(L.Flatten()(y)))


def transposed():
    """Transposed convolutions (TRANSPOSE_CONV, the output shape computed at
    run time): a SAME 3x3 at stride 2 with a fused ReLU, a VALID 2x2 at
    stride 2, and a VALID 3x3 at strides 1 and 2."""
    L = tf.keras.layers
    x = L.Input((5, 4, 3))
    y = L.Conv2DTranspose(6, 3, strides=2, padding="same", activation="relu")(x)
    y = L.Conv2DTranspose(4, 2, strides=2, padding="valid")(y)
    y = L.Conv2DTranspose(5, 3, strides=(1, 2), padding="valid")(y)
    return tf.keras.Model(x, L.Dense(3)(L.Flatten()(y)))


def input_residual():
    """The input is read by two layers (a convolution and the residual Add
    after it), so forwardLayer()'s caller must keep it until the Add."""
    L = tf.keras.layers
    x = L.Input((6, 6, 4))
    y = L.Conv2D(4, 3, padding="same", activation="relu")(x)
    y = L.Add()([x, y])
    return tf.keras.Model(x, L.Dense(3)(L.Flatten()(y)))


def elementwise_ops():
    """SUB of two maps and of a map from its own pooled [1, 1, 1, C] vector
    (the broadcast operand first, so the importer swaps the operands),
    MAXIMUM and MINIMUM of two maps, LEAKY_RELU, PRELU with one slope per
    channel, PAD over H and W and along the channels, and REDUCE_MAX over H
    and W (Keras' GlobalMaxPooling2D)."""
    L = tf.keras.layers
    x = L.Input((8, 7, 4))
    y = L.Conv2D(6, 3, padding="same")(x)
    d = L.Subtract()([y, L.Conv2D(6, 1)(x)])
    g = L.GlobalAveragePooling2D(keepdims=True)(d)
    d = L.Subtract()([g, d])
    m = L.Maximum()([d, L.Conv2D(6, 1)(x)])
    m = L.Minimum()([m, L.Conv2D(6, 1)(x)])
    m = L.LeakyReLU(0.1)(m)
    m = L.PReLU(shared_axes=[1, 2])(m)
    m = L.ZeroPadding2D(((1, 0), (2, 1)))(m)
    m = L.Lambda(lambda t: tf.pad(t, [[0, 0], [0, 0], [0, 0], [1, 2]]))(m)
    m = L.Conv2D(5, 3)(m)
    g = L.GlobalMaxPooling2D()(m)
    return tf.keras.Model(x, L.Dense(5)(g))


def constant_operands():
    """SUB and MAXIMUM by constants (a channel vector and a scalar), a
    REDUCE_MAX over the channels, a negative LEAKY_RELU slope, a PRELU with a
    slope per element, and ARG_MAX writing the model's output."""
    L = tf.keras.layers
    x = L.Input((6, 5, 3))
    y = L.Conv2D(4, 3, padding="same")(x)
    # After a max pool, so the converter cannot fold the constant into the
    # convolution's bias.
    y = L.MaxPooling2D(2)(y)
    y = L.Lambda(lambda t: t - tf.constant([0.1, -0.2, 0.3, 0.05]))(y)
    y = L.Lambda(lambda t: tf.maximum(t, 0.25))(y)
    y = L.Lambda(lambda t: tf.nn.leaky_relu(t, alpha=-0.3))(y)
    y = L.PReLU()(y)
    y = L.Lambda(lambda t: tf.reduce_max(t, axis=3))(y)
    y = L.Dense(9)(L.Flatten()(y))
    return tf.keras.Model(x, L.Lambda(lambda t: tf.argmax(t, axis=-1, output_type=tf.int32))(y))


def constant_first():
    """A constant with a value for each of the activation's as the first
    operand of SUB and MAXIMUM, and as either operand of ADD and MUL."""
    L = tf.keras.layers
    k = tf.constant(np.linspace(-1.0, 1.5, 6 * 5 * 4).reshape(1, 6, 5, 4), tf.float32)
    x = L.Input((6, 5, 3))
    y = L.Conv2D(4, 3, padding="same", activation="relu")(x)
    y = L.Lambda(lambda t: k - t)(y)
    y = L.Lambda(lambda t: tf.maximum(k, t))(y)
    y = L.Lambda(lambda t: k * t)(y)
    y = L.Lambda(lambda t: k + t)(y)
    return tf.keras.Model(x, L.Dense(7)(L.Flatten()(y)))


def sequence_ops():
    """A Keras sequence classifier: a dense layer on each step, a 1D
    convolution and GlobalAveragePooling1D (a MEAN over [1, T, C])."""
    L = tf.keras.layers
    x = L.Input((16, 3), batch_size=1)
    y = L.Dense(5, activation="relu")(x)
    y = L.Conv1D(6, 3)(y)
    return tf.keras.Model(x, L.Dense(4)(L.GlobalAveragePooling1D()(y)))


def relu_forms():
    """A RELU onto a grid of its own (behind a TANH) and the RELU and RELU6
    that the converter fuses into a max pool."""
    L = tf.keras.layers
    x = L.Input((12, 10, 3), batch_size=1)
    y = L.ReLU()(L.Activation("tanh")(L.Conv2D(4, 3)(x)))
    y = L.ReLU()(L.MaxPooling2D(2)(L.Conv2D(5, 3, padding="same")(y)))
    y = L.ReLU(6.0)(L.MaxPooling2D(2)(L.Conv2D(5, 3, padding="same")(y)))
    return tf.keras.Model(x, y)


def resize_ops():
    """RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR in every mode TFLite
    Micro runs: neither flag (tf.compat.v1's default), align_corners, and
    half_pixel_centers (tf.image.resize), upsampling
    and downsampling, by integer and by fractional factors. The first resize
    maps 26 rows to 22, where TFLite's float32 index differs from the exact
    quotient (output row 11 reads input row 12, not 13). The half-pixel
    nearest resize goes to a fractional size: doubling exactly, its indices
    equal those without the flag, so a kernel that ignored the flag would
    pass."""
    L = tf.keras.layers
    v1 = tf.compat.v1.image
    x = L.Input((26, 6, 3))
    y = L.Conv2D(4, 3, padding="same")(x)                                                  # 26 x 6
    y = L.Lambda(lambda t: v1.resize_nearest_neighbor(t, (22, 9)))(y)                      # 22 x 9
    y = L.Lambda(lambda t: v1.resize_bilinear(t, (13, 11), align_corners=True))(y)         # 13 x 11
    y = L.Lambda(lambda t: tf.image.resize(t, (26, 22)))(y)                                # 26 x 22
    y = L.Conv2D(4, 3, strides=2)(y)                                                       # 12 x 10
    y = L.Lambda(lambda t: tf.image.resize(t, (23, 17), method="nearest"))(y)              # 23 x 17
    y = L.Lambda(lambda t: v1.resize_nearest_neighbor(t, (9, 7), align_corners=True))(y)   # 9 x 7
    y = L.Lambda(lambda t: tf.image.resize(t, (5, 4)))(y)                                  # 5 x 4
    y = L.Lambda(lambda t: v1.resize_bilinear(t, (11, 3)))(y)                              # 11 x 3
    return tf.keras.Model(x, L.Dense(5)(L.Flatten()(y)))


def layout_ops():
    """SPLIT into equal pieces along the channels, SPLIT_V along H, TRANSPOSE (a 4-D one and one whose size-1 and adjacent
    dimensions collapse it), and BATCH_MATMUL of two activations plain,
    with adj_x, with adj_y, with a batch broadcast of the right operand, and
    by a constant."""
    L = tf.keras.layers
    x = L.Input((8, 6, 4))
    y = L.Conv2D(8, 3, padding="same")(x)                                            # 8 x 6 x 8
    a, b = L.Lambda(lambda t: tf.split(t, 2, axis=-1))(y)                            # 8 x 6 x 4 each
    top, c = L.Lambda(lambda t: tf.split(t, [3, 5], axis=1))(y)                      # 3 and 5 x 6 x 8
    t = L.Lambda(lambda v: tf.transpose(v, [0, 2, 1, 3]))(a)                         # 6 x 8 x 4
    q = L.Reshape((48, 4))(t)
    k = L.Reshape((48, 4))(b)
    s = L.Lambda(lambda v: tf.matmul(v[0], v[1], transpose_b=True))([q, k])          # 48 x 48
    s = L.Lambda(lambda v: tf.matmul(v[0], v[1]))([s, k])                            # 48 x 4
    g = L.Lambda(lambda v: tf.matmul(v[0], v[1], transpose_a=True))([s, q])          # 4 x 4
    h = L.Reshape((5, 48))(c)
    h = L.Lambda(lambda v: tf.transpose(v, [0, 2, 1]))(h)                            # 48 x 5
    heads = L.Reshape((2, 24, 5))(h)
    w = L.Reshape((1, 5, 4))(L.Dense(20)(L.Flatten()(g)))
    m = L.Lambda(lambda v: tf.matmul(v[0], v[1]))([heads, w])                        # 2 x 24 x 4
    # One constant matrix per head: no FULLY_CONNECTED can express it.
    m = L.Lambda(lambda v: tf.matmul(v, tf.constant(np.linspace(-1, 1, 24, dtype=np.float32).reshape(2, 4, 3))))(m)
    # An Add, not a concatenation: TFLite puts a concatenation's inputs on
    # one grid, which would tie the convolution's (through the splits) to
    # the matrix products' much wider one.
    return tf.keras.Model(x, L.Add()([L.Dense(5)(L.Flatten()(m)), L.Dense(5)(L.Flatten()(top))]))


def lstm_ops():
    """Two stacked LSTMs (Keras 2: see HAVE_TF_KERAS) with a STRIDED_SLICE
    and a SLICE between them; the second, without return_sequences, reads
    its last time step through another STRIDED_SLICE."""
    K = tf_keras
    x = K.Input((12, 6), batch_size=1)
    y = K.layers.LSTM(10, return_sequences=True)(x)
    y = K.layers.Lambda(lambda t: t[:, 2:, :])(y)
    y = K.layers.Lambda(lambda t: tf.slice(t, [0, 0, 1], [1, -1, 8]))(y)
    y = K.layers.LSTM(8)(y)
    return K.Model(x, K.layers.Dense(5)(y))


def edit_lstm(blob, change):
    """The model with change(model, subgraph, operator) applied to each
    UNIDIRECTIONAL_SEQUENCE_LSTM, repacked."""
    import flatbuffers
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
    sg = m.subgraphs[0]
    for op in sg.operators:
        oc = m.operatorCodes[op.opcodeIndex]
        if max(oc.builtinCode, oc.deprecatedBuiltinCode) == schema.BuiltinOperator.UNIDIRECTIONAL_SEQUENCE_LSTM:
            change(m, sg, op)
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def svdf_net(specs, inputs=12, in_scale=0.05, in_zp=-3, seed=0, batch=1):
    """An int8 model of SVDF and FULLY_CONNECTED operators written straight
    into the flatbuffer (TensorFlow has no SVDF layer to convert). Each spec
    is ("svdf", options) or ("fc", options); an SVDF's options are
    state_bits (8 or 16), rank, units, memory, state_scale, state_zp,
    out_scale, out_zp and bias (False leaves the bias out)."""
    import flatbuffers
    rng = np.random.default_rng(seed)
    I8, I16, I32 = schema.TensorType.INT8, schema.TensorType.INT16, schema.TensorType.INT32
    m = schema.ModelT()
    m.version = 3
    codes = {}
    bufs = [schema.BufferT()]
    tensors, ops = [], []

    def code(builtin):
        if builtin not in codes:
            oc = schema.OperatorCodeT()
            oc.builtinCode = oc.deprecatedBuiltinCode = builtin
            oc.version = 1
            codes[builtin] = len(codes)
        return codes[builtin]

    def tensor(name, shape, ttype, scale, zp, data=None, var=False):
        t = schema.TensorT()
        t.name, t.shape, t.type, t.isVariable = name, np.array(shape, np.int32), ttype, var
        t.buffer = 0
        if data is not None:
            b = schema.BufferT()
            b.data = np.frombuffer(data.tobytes(), dtype=np.uint8)
            bufs.append(b)
            t.buffer = len(bufs) - 1
        q = schema.QuantizationParametersT()
        q.scale, q.zeroPoint = np.array([scale], np.float32), np.array([zp], np.int64)
        t.quantization = q
        tensors.append(t)
        return len(tensors) - 1

    x = tensor("x", [batch, inputs], I8, in_scale, in_zp)
    n, s_in = inputs, in_scale
    for k, (kind, o) in enumerate(specs):
        op = schema.OperatorT()
        if kind == "svdf":
            bits, rank, units, memory = o.get("state_bits", 16), o.get("rank", 2), o.get("units", 5), o.get("memory", 6)
            nf = units * rank
            st = I16 if bits == 16 else I8
            lim = 32767 if bits == 16 else 127
            wt_scale = 2e-5 if bits == 16 else 0.01
            s_s = o.get("state_scale", 0.0004 if bits == 16 else 0.06)
            s_out = o.get("out_scale", 0.02 if bits == 16 else 0.5)
            wf = tensor(f"wf{k}", [nf, n], I8, 0.004, 0, rng.integers(-127, 128, (nf, n)).astype(np.int8))
            wt = tensor(f"wt{k}", [nf, memory], st, wt_scale, 0,
                        rng.integers(-lim, lim + 1, (nf, memory)).astype(np.int16 if bits == 16 else np.int8))
            b = tensor(f"b{k}", [units], I32, float(np.float32(s_s) * np.float32(wt_scale)), 0,
                       rng.integers(-2000, 2000, units).astype(np.int32))
            state = tensor(f"state{k}", [batch, nf * memory], st, s_s, o.get("state_zp", 0), var=True)
            y = tensor(f"y{k}", [batch, units], I8, s_out, o.get("out_zp", -20))
            op.opcodeIndex = code(schema.BuiltinOperator.SVDF)
            op.inputs = np.array([x, wf, wt, b if o.get("bias", True) else -1, state], np.int32)
            op.builtinOptionsType = schema.BuiltinOptions.SVDFOptions
            op.builtinOptions = schema.SVDFOptionsT()
            op.builtinOptions.rank = rank
            op.builtinOptions.fusedActivationFunction = fb.ACT_RELU
            n_out = units
        else:
            units, w_scale = o.get("units", 8), 0.01
            s_out = o.get("out_scale", 0.1)
            w = tensor(f"w{k}", [units, n], I8, w_scale, 0, rng.integers(-127, 128, (units, n)).astype(np.int8))
            b = tensor(f"b{k}", [units], I32, float(np.float32(s_in) * np.float32(w_scale)), 0,
                       rng.integers(-500, 500, units).astype(np.int32))
            y = tensor(f"y{k}", [batch, units], I8, s_out, o.get("out_zp", 3))
            op.opcodeIndex = code(schema.BuiltinOperator.FULLY_CONNECTED)
            op.inputs = np.array([x, w, b], np.int32)
            op.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
            op.builtinOptions = schema.FullyConnectedOptionsT()
            n_out = units
        op.outputs = np.array([y], np.int32)
        ops.append(op)
        x, n, s_in = y, n_out, s_out
    g = schema.SubGraphT()
    g.tensors, g.operators = tensors, ops
    g.inputs, g.outputs = np.array([0], np.int32), np.array([x], np.int32)
    m.subgraphs, m.buffers = [g], bufs
    m.operatorCodes = [None] * len(codes)
    for builtin, idx in codes.items():
        oc = schema.OperatorCodeT()
        oc.builtinCode = oc.deprecatedBuiltinCode = builtin
        oc.version = 1
        m.operatorCodes[idx] = oc
    m.description = "svdf"
    out = flatbuffers.Builder(1 << 16)
    out.Finish(m.Pack(out), file_identifier=b"TFL3")
    return bytes(out.Output())


def edit_ops(blob, builtin, change):
    """The model with change(model, subgraph, operator) applied to each
    operator of one builtin kind, repacked."""
    import flatbuffers
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
    sg = m.subgraphs[0]
    for op in sg.operators:
        oc = m.operatorCodes[op.opcodeIndex]
        if max(oc.builtinCode, oc.deprecatedBuiltinCode) == builtin:
            change(m, sg, op)
    b = flatbuffers.Builder(1 << 20)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def stream_time_h():
    """Time along H, frames of 5 x 3 values. One tensor (a) is read by
    windows of 3 and of 5 frames, so its history serves two offsets; a
    residual Add joins two paths of equal time extent; a max pool, an average
    pool and a mean over time and a Dense over the last 16 frames all read a
    window of frames."""
    L = tf.keras.layers
    x = L.Input((26, 5, 3))
    a = L.Conv2D(6, (3, 3), activation="relu")(x)                   # 24 frames x 3 x 6
    b = L.DepthwiseConv2D((3, 1), activation="relu6")(a)           # 22
    b = L.DepthwiseConv2D((3, 1))(b)                               # 20
    c = L.DepthwiseConv2D((5, 1))(a)                               # 20
    y = L.Add()([b, c])
    y = L.MaxPooling2D((2, 1), strides=(1, 1))(y)                  # 19
    y = L.Conv2D(8, (1, 3), activation="relu")(y)                  # 19 x 1 x 8
    m = L.AveragePooling2D((4, 1), strides=(1, 1))(y)              # 16
    g = L.Lambda(lambda v: tf.reduce_mean(v, axis=[1, 2], keepdims=True))(m)
    d = L.Dense(6)(L.Flatten()(m))
    g = L.Dense(6)(L.Flatten()(g))
    return tf.keras.Model(x, L.Add()([d, g]))


def stream_time_w():
    """Keras Conv1D layers: TFLite runs them as 2D convolutions over
    [1][T][C] (EXPAND_DIMS first), so time is along W."""
    L = tf.keras.layers
    x = L.Input((20, 4))
    y = L.Conv1D(8, 3, activation="relu")(x)
    y = L.DepthwiseConv1D(5)(y)
    y = L.Conv1D(6, 1, activation="tanh")(y)
    return tf.keras.Model(x, L.Dense(5)(L.Flatten()(y)))


def eegnet(activation="elu"):
    """An EEGNet (temporal convolution, depthwise convolution over the
    electrodes, separable convolution) of 8 electrodes and 64 samples."""
    L = tf.keras.layers
    x = L.Input((8, 64, 1))
    y = L.Conv2D(4, (1, 16), padding="same")(x)
    y = L.DepthwiseConv2D((8, 1), depth_multiplier=2)(y)
    y = L.AveragePooling2D((1, 4))(L.Activation(activation)(y))
    y = L.Conv2D(8, 1)(L.DepthwiseConv2D((1, 8), padding="same")(y))
    y = L.AveragePooling2D((1, 4))(L.Activation(activation)(y))
    return tf.keras.Model(x, L.Dense(4, activation="softmax")(L.Flatten()(y)))


def stream_elu():
    """A window of 20 frames of 4 values with an ELU between convolutions."""
    L = tf.keras.layers
    x = L.Input((20, 1, 4))
    y = L.Activation("elu")(L.Conv2D(8, (3, 1))(x))
    y = L.DepthwiseConv2D((5, 1))(y)
    return tf.keras.Model(x, L.Dense(5)(L.Flatten()(L.Activation("elu")(y))))


def stream_sequence():
    """A sequence-to-sequence model: the output spans 16 frames, of which a
    step returns the newest, and it depends on only 5 input frames, fewer
    than the window."""
    L = tf.keras.layers
    x = L.Input((20, 1, 4))
    y = L.Conv2D(8, (3, 1), activation="relu")(x)
    y = L.Conv2D(3, (3, 1))(y)
    return tf.keras.Model(x, y)


# ----------------------------------------------------------------------------
# Tests.
# ----------------------------------------------------------------------------


class ArithmeticMirrors(unittest.TestCase):
    """Runs without TensorFlow: the integer helpers on hand-checked values."""

    def test_quantize_multiplier(self):
        self.assertEqual(tt.quantize_multiplier_tflite(0.5), (1 << 30, 0))
        self.assertEqual(tt.quantize_multiplier_tflite(1.0), (1 << 30, 1))
        self.assertEqual(tt.quantize_multiplier_tflite(0.0), (0, 0))
        q, s = tt.quantize_multiplier_tflite(0.0123)
        self.assertAlmostEqual(q * 2.0 ** (s - 31), 0.0123, places=9)

    def test_multiply_by_quantized_multiplier(self):
        # 0.5 is one doubling high multiply, which rounds half up; 0.25 adds
        # a rounding right shift (half away from zero), so TFLite rounds
        # twice: 5 * 0.25 -> round(2.5) = 3 -> round(1.5) = 2.
        q, s = tt.quantize_multiplier_tflite(0.5)
        for x in range(-1000, 1001):
            self.assertEqual(tt.multiply_by_quantized_multiplier(x, q, s), int(np.floor(x / 2 + 0.5)), x)
        q, s = tt.quantize_multiplier_tflite(0.25)
        for x, want in ((5, 2), (6, 2), (7, 2), (-5, -1), (-6, -2), (-7, -2), (1000, 250)):
            self.assertEqual(tt.multiply_by_quantized_multiplier(x, q, s), want, x)

    def test_single_rounding(self):
        # Once: round(5 * 0.25) = 1, and -1.5 rounds up to -1.
        q, s = tt.quantize_multiplier_tflite(0.25)
        for x, want in ((5, 1), (6, 2), (7, 2), (-5, -1), (-6, -1), (-7, -2), (1000, 250)):
            self.assertEqual(tt.multiply_by_quantized_multiplier(x, q, s, True), want, x)
        for real in (0.5, 0.75, 1.0, 3.7):   # no right shift: both agree
            q, s = tt.quantize_multiplier_tflite(real)
            for x in range(-300, 301):
                self.assertEqual(tt.multiply_by_quantized_multiplier(x, q, s, True),
                                 tt.multiply_by_quantized_multiplier(x, q, s), (real, x))

    def test_constants_that_depend_on_the_rounding(self):
        cg = tt.cg
        self.assertEqual(cg.softmax_params(0.1), cg.softmax_params(0.1, single=True))
        # An input scale of 20 is past the single form's cap only, 40 past both.
        self.assertEqual(cg.softmax_params(20.0), (5 << 28, 31, 0))
        self.assertEqual(cg.softmax_params(40.0), (tt.INT32_MAX, 31, 0))
        for scale in (20.0, 40.0):
            self.assertEqual(cg.softmax_params(scale, single=True), (tt.INT32_MAX - 1, 30, -1))
        self.assertEqual(cg.per_rounding("a\n", "a\n"), "a\n")
        self.assertEqual(cg.per_rounding("a\n", "b\n"), "#if TINYMIND_SINGLE_ROUNDING\nb\n#else\na\n#endif\n")

    def test_activation_range(self):
        self.assertEqual(tt.activation_range(fb.ACT_NONE, 0.1, 3, "t"), (-128, 127))
        self.assertEqual(tt.activation_range(fb.ACT_RELU, 0.1, 3, "t"), (3, 127))
        self.assertEqual(tt.activation_range(fb.ACT_RELU6, 0.1, -10, "t"), (-10, 50))
        self.assertEqual(tt.activation_range(fb.ACT_RELU_N1_TO_1, 0.01, 0, "t"), (-100, 100))
        with self.assertRaises(ValueError):
            tt.activation_range(fb.ACT_TANH, 0.1, 0, "t")

    def test_fixed_point_functions(self):
        # Spot values against the real functions (raw Q4.27 in, Q0.31 out).
        for v in (-7.5, -2.0, -0.3, 0.0, 0.3, 1.0, 4.0, 7.9):
            raw = int(round(v * (1 << 27)))
            self.assertAlmostEqual(tt.fixed_point_logistic(raw, 4) / 2.0 ** 31, 1 / (1 + np.exp(-v)), places=6)
            self.assertAlmostEqual(tt.fixed_point_tanh(raw, 4) / 2.0 ** 31, np.tanh(v), places=6)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
class FlatbufferReader(unittest.TestCase):
    """tflite_flatbuffer returns what TensorFlow's schema reader returns."""

    def test_flexbuffer_maps(self):
        """read_flexbuffer_map equals the flatbuffers package's decoder on
        random maps of ints, floats and bools of every width."""
        from flatbuffers import flexbuffers
        rng = np.random.default_rng(1)
        for _ in range(300):
            d = {}
            for i in range(int(rng.integers(1, 12))):
                key = f"key_{i}_" + "x" * int(rng.integers(0, 20))
                kind = int(rng.integers(0, 4))
                if kind == 0:
                    d[key] = int(rng.integers(-2 ** 40, 2 ** 40)) if rng.integers(2) else int(rng.integers(-100, 100))
                elif kind == 1:
                    d[key] = float(rng.standard_normal() * 10.0 ** int(rng.integers(-5, 5)))
                elif kind == 2:
                    d[key] = bool(rng.integers(2))
                else:
                    d[key] = float(np.float32(rng.uniform(0, 1)))
            fbb = flexbuffers.Builder()
            with fbb.Map():
                for key, v in d.items():
                    if isinstance(v, bool):
                        fbb.Bool(key, v)
                    elif isinstance(v, int):
                        fbb.Int(key, v)
                    else:
                        fbb.Float(key, v)
            raw = bytes(fbb.Finish())
            self.assertEqual(fb.read_flexbuffer_map(raw), flexbuffers.Loads(raw))

    def check(self, blob):
        mine = fb.read_tflite(blob)
        ref = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
        self.assertEqual(mine.version, ref.version)
        sg = ref.subgraphs[0]
        self.assertEqual(mine.inputs, list(sg.inputs))
        self.assertEqual(mine.outputs, list(sg.outputs))
        self.assertEqual(len(mine.tensors), len(sg.tensors))
        for t, r in zip(mine.tensors, sg.tensors):
            self.assertEqual(t.name, r.name.decode())
            self.assertEqual(t.shape, [] if r.shape is None else [int(v) for v in r.shape])
            self.assertEqual(t.signature, [] if r.shapeSignature is None else [int(v) for v in r.shapeSignature])
            self.assertEqual(t.type, r.type)
            data = ref.buffers[r.buffer].data
            if data is None or len(data) == 0:
                self.assertIsNone(t.data)
            else:
                self.assertEqual(t.data.tobytes(), bytes(np.asarray(data, dtype=np.uint8)))
            q = r.quantization
            scales = [] if q is None or q.scale is None else [float(v) for v in q.scale]
            zps = [] if q is None or q.zeroPoint is None else [int(v) for v in q.zeroPoint]
            self.assertEqual(t.scales, scales)
            self.assertEqual(t.zero_points, zps)
            self.assertEqual(t.quantized_dimension, 0 if q is None else q.quantizedDimension)
        names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
        self.assertEqual(len(mine.operators), len(sg.operators))
        for o, r in zip(mine.operators, sg.operators):
            code = ref.operatorCodes[r.opcodeIndex]
            self.assertEqual(o.op, names[max(code.builtinCode, code.deprecatedBuiltinCode)])
            self.assertEqual(o.inputs, [int(v) for v in r.inputs])
            self.assertEqual(o.outputs, [int(v) for v in r.outputs])
            opts = r.builtinOptions
            for key, value in o.options.items():
                camel = key.split("_")[0] + "".join(w.title() for w in key.split("_")[1:])
                camel = camel.replace("Factor", "Factor")
                ref_value = getattr(opts, camel)
                if isinstance(value, float):
                    self.assertEqual(np.float32(value), np.float32(ref_value), (o.op, key))
                else:
                    self.assertEqual(value, ref_value, (o.op, key))

    def test_reader_matches_tensorflow(self):
        for build, seed in ((residual_cnn, 1), (gap_sigmoid, 2), (mlp_tanh, 3), (global_avgpool_relu, 4),
                            (elementwise_ops, 21), (constant_operands, 22), (resize_ops, 23),
                            (layout_ops, 24)) + (((lstm_ops, 30),) if HAVE_TF_KERAS else ()):
            blob = convert(build(), seed=seed)
            self.check(blob)
        self.check(convert(mlp_tanh(), seed=5, int_io=False))

    def test_rejects_other_files(self):
        with self.assertRaises(ValueError):
            fb.read_tflite(b"\x00" * 64)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
class ExhaustiveOps(unittest.TestCase):
    """The tables and parameters the importer computes equal TFLM's output for
    every int8 input."""

    def single_op(self, layer_fn, shape, spread, seed):
        x = tf.keras.layers.Input(shape)
        return convert(tf.keras.Model(x, layer_fn(x)), seed=seed, input_spread=spread)

    def test_logistic_and_tanh_tables(self):
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        cases = 0
        for kind in ("sigmoid", "tanh"):
            for k, spread in enumerate((0.05, 0.3, 1.0, 2.5, 6.0, 15.0, 60.0)):
                blob = self.single_op(lambda x: tf.keras.layers.Activation(kind)(x), (256,), spread, 10 + k)
                layers = tt.parse_tflite_model(blob)
                self.assertEqual(len(layers), 1)
                want = tflm_run(blob, q).reshape(-1).astype(int).tolist()
                self.assertEqual(layers[0].lut, want, (kind, spread, layers[0].input_scale, layers[0].input_zp))
                cases += 1
        self.assertEqual(cases, 14)

    def test_hard_swish_table(self):
        """TFLM's HARD_SWISH for every int8 input, over input ranges from
        +-0.1 to +-120: below about +-1.5 the reluish multiplier shifts
        right, above it left (with TFLM's saturation), so both branches of
        the port are checked."""
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        exponents = set()
        for k, spread in enumerate((0.05, 0.3, 1.0, 2.5, 6.0, 15.0, 60.0)):
            blob = self.single_op(lambda x: tf.keras.layers.Activation("hard_swish")(x), (256,), spread, 20 + k)
            self.assertIn("HARD_SWISH", [o.op for o in fb.read_tflite(blob).operators])
            layers = tt.parse_tflite_model(blob)
            self.assertEqual(len(layers), 1)
            want = tflm_run(blob, q).reshape(-1).astype(int).tolist()
            self.assertEqual(layers[0].lut, want, (spread, layers[0].input_scale, layers[0].input_zp))
            hires = float(np.float32(np.float32(1.0 / 128.0) * np.float32(layers[0].input_scale)))
            exponents.add(np.sign(tt.quantize_multiplier_tflite(hires / float(np.float32(3.0 / 32768.0)))[1]))
        self.assertTrue({-1, 1} <= exponents, exponents)

    def test_leaky_relu_table(self):
        """TFLM's LEAKY_RELU for every int8 input, with slopes below 0, between
        0 and 1 and above 1 (the alpha multiplier then shifts left), over
        input ranges from +-0.1 to +-120."""
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        cases = 0
        for alpha in (-0.4, 0.01, 0.2, 0.75, 3.0):
            for k, spread in enumerate((0.05, 1.0, 6.0, 60.0)):
                blob = self.single_op(lambda x: tf.keras.layers.Lambda(
                    lambda t: tf.nn.leaky_relu(t, alpha=alpha))(x), (256,), spread, 50 + k)
                self.assertIn("LEAKY_RELU", [o.op for o in fb.read_tflite(blob).operators])
                layers = tt.parse_tflite_model(blob)
                self.assertEqual([l.op_type for l in layers], ["LeakyRelu"])
                want = tflm_run(blob, q).reshape(-1).astype(int).tolist()
                self.assertEqual(rounded_lut(layers[0]), want, (alpha, spread, layers[0].input_scale, layers[0].input_zp))
                self.assertGreater(len(set(want)), 16)
                cases += 1
        self.assertEqual(cases, 20)

    def test_elu_table(self):
        """ELU, which the converter writes as DEQUANTIZE -> ELU -> QUANTIZE:
        the one table equals TFLM's result for every int8 input, at the
        grids calibrated for seven input ranges and at 200 random scale pairs
        patched into the converted model, and one pair (2^-4 and 2^-3) that
        puts half of the positive outputs exactly between two steps."""
        import struct
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        rng = np.random.default_rng(43)
        for k, spread in enumerate((0.05, 0.3, 1.0, 2.5, 6.0, 15.0, 60.0)):
            blob = self.single_op(tf.keras.layers.Activation("elu"), (256,), spread, 60 + k)
            self.assertEqual([o.op for o in fb.read_tflite(blob).operators], ["DEQUANTIZE", "ELU", "QUANTIZE"])
            layers = tt.parse_tflite_model(blob)
            self.assertEqual([l.op_type for l in layers], ["Elu"])
            want = tflm_run(blob, q).reshape(-1).astype(int).tolist()
            self.assertEqual(layers[0].lut, want, (spread, layers[0].input_scale, layers[0].input_zp))
            self.assertGreater(len(set(want)), 100)
        blob = bytearray(blob)
        m = fb.read_tflite(bytes(blob))
        offsets = []
        for idx in (m.inputs[0], m.outputs[0]):
            pattern = struct.pack("<f", m.tensors[idx].scales[0])
            self.assertEqual(blob.count(pattern), 1)
            offsets.append(blob.index(pattern))
        for k in range(201):
            s_in = np.float32(10 ** rng.uniform(-3.5, 0))
            s_out = np.float32(s_in * np.float32(10 ** rng.uniform(-1.0, 0.4)))
            if k == 0:
                s_in, s_out = np.float32(0.0625), np.float32(0.125)
            blob[offsets[0]:offsets[0] + 4] = struct.pack("<f", float(s_in))
            blob[offsets[1]:offsets[1] + 4] = struct.pack("<f", float(s_out))
            layers = tt.parse_tflite_model(bytes(blob))
            self.assertEqual(np.float32(layers[0].input_scale), s_in)
            self.assertEqual(layers[0].lut, tflm_run(bytes(blob), q).reshape(-1).astype(int).tolist(),
                             (float(s_in), float(s_out)))

    def test_elu_refusals(self):
        """An ELU TFLiteConverter leaves in float beyond itself: another
        float operator reads its input, or its output, or the model returns
        its float output."""
        L = tf.keras.layers
        x = L.Input((16,))
        y = L.Dense(8)(x)
        for out, float_io in ((L.Add()([L.Activation("elu")(y), L.Lambda(tf.sin)(y)]), False),
                              (L.Lambda(tf.sin)(L.Activation("elu")(y)), False),
                              (L.Activation("elu")(y), True)):
            blob = convert(tf.keras.Model(x, out), seed=62, int_io=not float_io)
            self.assertIn("ELU", [o.op for o in fb.read_tflite(blob).operators])
            with self.assertRaisesRegex(ValueError, "DEQUANTIZE"):
                tt.parse_tflite_model(blob)

    def test_leaky_relu_double_rescales(self):
        """TFLM computes LEAKY_RELU's two multipliers in double from the
        float32 scales and alpha (tflite-micro #3274; before it, in float32).
        The two differ in an output only for an occasional scale pair, so
        pairs where they do, on the identity side and on the alpha side, are
        searched for, written into the model's quantization parameters, and
        TFLM's output for every int8 input must equal the importer's table
        and not the float32 one."""
        import struct
        f = np.float32
        qm = tt.quantize_multiplier_tflite
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        for alpha, seed in ((-0.4, 60), (0.2, 61)):
            blob = bytearray(self.single_op(lambda x: tf.keras.layers.Lambda(
                lambda t: tf.nn.leaky_relu(t, alpha=alpha))(x), (256,), 1.0, seed))
            m = fb.read_tflite(bytes(blob))
            offsets = []
            for idx in (m.inputs[0], m.outputs[0]):
                pattern = struct.pack("<f", m.tensors[idx].scales[0])
                self.assertEqual(blob.count(pattern), 1)
                offsets.append(blob.index(pattern))
            zi, zo = (int(m.tensors[i].zero_points[0]) for i in (m.inputs[0], m.outputs[0]))
            a = f(m.operators[0].options["alpha"])
            rng = np.random.default_rng(seed)
            found = {}
            for _ in range(200000):
                si = f(10 ** rng.uniform(-3, 0))
                so = f(si * f(10 ** rng.uniform(-0.5, 0.3)))
                single = tt.leaky_relu_table(zi, zo, qm(float(f(f(si * a) / so))), qm(float(f(si / so))), SINGLE)
                double = tt.leaky_relu_table(zi, zo, qm(float(si) * float(a) / float(so)),
                                             qm(float(si) / float(so)), SINGLE)
                for side, ks in (("identity", range(zi + 128, 256)), ("alpha", range(0, zi + 128))):
                    if side not in found and any(single[k] != double[k] for k in ks):
                        found[side] = (si, so, single, double)
                if len(found) == 2:
                    break
            self.assertEqual(sorted(found), ["alpha", "identity"], alpha)
            for side, (si, so, single, double) in found.items():
                blob[offsets[0]:offsets[0] + 4] = struct.pack("<f", float(si))
                blob[offsets[1]:offsets[1] + 4] = struct.pack("<f", float(so))
                layers = tt.parse_tflite_model(bytes(blob))
                self.assertEqual(rounded_lut(layers[0]), double)
                want = tflm_run(bytes(blob), q).reshape(-1).astype(int).tolist()
                self.assertEqual(want, double, (alpha, side, float(si), float(so)))
                self.assertNotEqual(want, single, (alpha, side))

    def test_gelu_table(self):
        """GELU, exact and approximate, for every int8 input against
        TensorFlow Lite's reference kernel (TFLM has no GELU kernel): at the
        grids the converter calibrates for seven input ranges, and at 100
        random scale pairs per form patched into the converted model."""
        import struct
        q = np.arange(-128, 128, dtype=np.int8)
        rng = np.random.default_rng(41)
        for approximate in (False, True):
            def gelu(x):
                return tf.keras.layers.Lambda(lambda t: tf.nn.gelu(t, approximate=approximate))(x)
            for k, spread in enumerate((0.05, 0.3, 1.0, 2.5, 6.0, 15.0, 60.0)):
                blob = self.single_op(gelu, (256,), spread, 40 + k)
                ops = fb.read_tflite(blob).operators
                self.assertEqual([o.op for o in ops], ["GELU"])
                self.assertEqual(ops[0].options["approximate"], approximate)
                layers = tt.parse_tflite_model(blob)
                want = tflite_reference_int8_outputs(blob, [q]).reshape(-1).tolist()
                self.assertEqual(layers[0].lut, want, (approximate, spread))
            # The same model with other scales written into its quantization
            # parameters: each scale's float32 bytes occur once in the file.
            blob = bytearray(blob)
            m = fb.read_tflite(bytes(blob))
            offsets = []
            for idx in (m.inputs[0], m.outputs[0]):
                pattern = struct.pack("<f", m.tensors[idx].scales[0])
                self.assertEqual(blob.count(pattern), 1)
                offsets.append(blob.index(pattern))
            for _ in range(100):
                s_in = np.float32(10 ** rng.uniform(-3.5, 0))
                s_out = np.float32(s_in * np.float32(10 ** rng.uniform(-0.6, 0.4)))
                blob[offsets[0]:offsets[0] + 4] = struct.pack("<f", float(s_in))
                blob[offsets[1]:offsets[1] + 4] = struct.pack("<f", float(s_out))
                layers = tt.parse_tflite_model(bytes(blob))
                self.assertEqual(np.float32(layers[0].input_scale), s_in)
                want = tflite_reference_int8_outputs(bytes(blob), [q]).reshape(-1).tolist()
                self.assertEqual(layers[0].lut, want, (approximate, float(s_in), float(s_out)))

    def test_mean(self):
        for k, shape in enumerate(((4, 4, 3), (3, 5, 2), (6, 6, 4), (1, 7, 5), (16, 16, 2), (5, 5, 3))):
            for spread in (0.2, 3.0):
                blob = self.single_op(lambda x: tf.keras.layers.GlobalAveragePooling2D()(x), shape, spread, 30 + k)
                layers = tt.parse_tflite_model(blob)
                self.assertEqual([l.op_type for l in layers], ["Mean"])
                rng = np.random.default_rng(k)
                lay = layers[0]
                for _ in range(40):
                    q = rng.integers(-128, 128, size=(1,) + shape).astype(np.int8)
                    want = tflm_run(blob, q).reshape(-1).astype(int)
                    acc = (q.reshape(-1, shape[2]).astype(np.int64) - lay.input_zp).sum(axis=0)
                    got = [max(-128, min(127, rescale(
                        int(a), lay.multipliers[0], -lay.shifts[0]) + lay.output_zp)) for a in acc]
                    self.assertEqual(got, want.tolist(), (shape, spread))


@unittest.skipIf(GXX is None, "needs g++")
class WeightedSumLimit(unittest.TestCase):
    """Runs without tensorflow: the generator refuses a layer whose int32
    accumulator some input overflows, and one at the limit runs clean."""

    # 127 * 255 per input: the most int32 holds, and what is left for a bias.
    PER_INPUT = 127 * 255
    LIMIT = 0x7FFFFFFF // PER_INPUT

    @staticmethod
    def record(op_type, weight, zp=-128, bias=None, bits=8, geometry=None):
        ratio = 1.0 / (1 << 24)
        mult, shift = tt.ti.quantize_multiplier(ratio)
        n = int(np.prod(weight.shape[1:]))
        return tt.ti.OnnxQuantizedLayer(
            op_type=op_type, name="layer", input_name="x", input_scale=1.0, input_zp=zp, output_name="y",
            output_scale=float(1 << 24), output_zp=0, weight=weight, weight_scale=1.0, weight_scales=[1.0],
            bias=bias, bias_scale=1.0, multipliers=[mult], shifts=[shift],
            geometry=geometry or {"NumInputs": n, "NumOutputs": weight.shape[0]}, sources=[-1],
            act_min=-(1 << (bits - 1)), act_max=(1 << (bits - 1)) - 1, activation_bits=bits)

    def test_refused_past_the_limit(self):
        full = np.full((2, self.LIMIT + 1), 127, dtype=np.int8)
        full[0] = 1
        with self.assertRaisesRegex(ValueError, "layer: the sum of output channel 1 can reach"):
            tt.cg.check_weighted_sums([self.record("Dense", full)])
        for op, shape in (("Conv", (1, 67, 33, 32)), ("ConvTranspose", (1, 67, 33, 32)), ("DepthwiseConv", (1, 266, 266)),
                          ("SVDF", (1, 70000))):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "past the int32 accumulator"):
                tt.cg.check_weighted_sums([self.record(op, np.full(shape, -127, dtype=np.int8))])
        # The model's header generation runs the check.
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "past the int32 accumulator"):
            tt.cg.emit_model_header(os.path.join(d, "m.hpp"), "net", [self.record("Dense", full)], "w.hpp")

    def test_bound_uses_the_weights_zero_point_and_bias(self):
        # Small weights, or a centered zero point, let a larger layer through.
        tt.cg.check_weighted_sums([self.record("Dense", np.full((1, 1000000), 8, dtype=np.int8))])
        n = 0x7FFFFFFF // (127 * 128)
        tt.cg.check_weighted_sums([self.record("Dense", np.full((1, n), 127, dtype=np.int8), zp=0)])
        with self.assertRaises(ValueError):
            tt.cg.check_weighted_sums([self.record("Dense", np.full((1, n + 1), 127, dtype=np.int8), zp=0)])
        weight = np.full((1, self.LIMIT), 127, dtype=np.int8)
        spare = 0x7FFFFFFF - self.LIMIT * self.PER_INPUT
        for sign in (-1, 1):
            tt.cg.check_weighted_sums([self.record("Dense", weight, bias=np.array([sign * spare], dtype=np.int32))])
            with self.assertRaises(ValueError):
                tt.cg.check_weighted_sums(
                    [self.record("Dense", weight, bias=np.array([sign * (spare + 1)], dtype=np.int32))])

    def test_16x8_int32_bias_warns(self):
        for n, dtype, warns in ((516, np.int32, False), (517, np.int32, True), (5000, np.int64, False)):
            layer = self.record("Dense", np.full((1, n), 127, dtype=np.int8), zp=0, bits=16,
                                bias=np.zeros(1, dtype=dtype))
            with self.subTest(n=n, dtype=dtype.__name__), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                tt.cg.check_weighted_sums([layer])
                self.assertEqual(len(caught), int(warns))

    def test_weights_only_import_checks_the_sums(self):
        with tempfile.TemporaryDirectory() as d:
            path, model = os.path.join(d, "w.hpp"), os.path.join(d, "m.hpp")
            full = self.record("Dense", np.full((1, self.LIMIT + 1), 127, dtype=np.int8))
            with mock.patch.object(tt, "parse_tflite_model", return_value=[full]), \
                    self.assertRaisesRegex(ValueError, "past the int32 accumulator"):
                tt.import_tflite_model("m.tflite", path, "net")
            self.assertFalse(os.path.exists(path))
            # A 16x8 layer warns, once whichever way it is imported.
            wide = self.record("Dense", np.full((1, 517), 127, dtype=np.int8), zp=0, bits=16,
                               bias=np.zeros(1, dtype=np.int32))
            for run in (lambda: tt.import_tflite_model("m.tflite", path, "net"),
                        lambda: tt.import_tflite_model_with_code("m.tflite", path, model, "net")):
                with mock.patch.object(tt, "parse_tflite_model", return_value=[wide]), \
                        warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    run()
                self.assertEqual(len(caught), 1)
                self.assertTrue(os.path.exists(path))

    @staticmethod
    def svdf(bits, memory, time, bias=0):
        # Every feature product saturates the state at both ends.
        return tt.ti.OnnxQuantizedLayer(
            op_type="SVDF", name="svdf", input_name="x", input_scale=1.0, input_zp=0, output_name="y",
            output_scale=1.0, output_zp=0, weight=np.full((1, 4), 127, dtype=np.int8), weight_scale=1.0,
            weight_scales=[1.0], bias=np.array([bias], dtype=np.int32), multipliers=[1 << 30], shifts=[20],
            time_weight=np.full((1, memory), time, dtype=np.int16 if bits == 16 else np.int8),
            geometry={"NumInputs": 4, "NumUnits": 1, "Rank": 1, "MemorySize": memory, "StateBits": bits,
                      "StateZeroPoint": 0, "FeatureMultiplier": 1 << 30, "FeatureShift": -1}, sources=[-1])

    def test_svdf_history_warns(self):
        # 32767 * 32768 twice, plus a bias, is the most int32 holds.
        spare = 0x7FFFFFFF - 2 * 32767 * 32768
        for bits, memory, time, bias, warns in ((16, 2, 32767, 0, False), (16, 2, 32767, -spare, False),
                                                (16, 2, 32767, -spare - 1, True), (16, 3, 32767, 0, True),
                                                (16, 32, 1000, 0, False), (8, 32, 127, 0, False)):
            layer = self.svdf(bits, memory, time, bias)
            with self.subTest(bits=bits, memory=memory, bias=bias), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                tt.cg.check_weighted_sums([layer, layer])
                self.assertEqual(len(caught), int(warns))
                if warns:
                    self.assertIn("svdf: an SVDF whose 32-bit sum", str(caught[0].message))
        self.assertEqual(tt.cg.svdf_time_sum_bound(self.svdf(16, 3, 32767)), 3 * 32767 * 32768)

    def test_svdf_int8_state_warns(self):
        # The feature product reaches both ends of int8, so any zero point but
        # 0 takes an entry past one of them; with a small multiplier it stays
        # within +-64, and a zero point of 63 or -64 is the last that fits.
        for zp, small, warns in ((0, False, False), (1, False, True), (-1, False, True),
                                 (63, True, False), (64, True, True), (-64, True, False), (-65, True, True)):
            layer = self.svdf(8, 4, 1)
            layer.geometry["StateZeroPoint"] = zp
            if small:
                # 4 * 127 * x for x in [-128, 127], times 64 / 65024.
                layer.geometry["FeatureMultiplier"], shift = tt.quantize_multiplier_tflite(64 / 65024)
                layer.geometry["FeatureShift"] = -shift
            with self.subTest(zp=zp, small=small), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                tt.cg.check_weighted_sums([layer, layer])
                self.assertEqual(len(caught), int(warns))
                if warns:
                    self.assertIn("svdf: an SVDF whose int8 state", str(caught[0].message))

    def test_a_layer_at_the_limit_does_not_overflow(self):
        weight = np.full((1, self.LIMIT), 127, dtype=np.int8)
        spare = 0x7FFFFFFF - self.LIMIT * self.PER_INPUT
        layer = self.record("Dense", weight, bias=np.array([spare], dtype=np.int32))
        main = """
#include "m.hpp"
#include <cstdio>
#include <vector>
int main()
{
    for (int v : {-128, 127, 0})
    {
        std::vector<int8_t> x(@N@, static_cast<int8_t>(v));
        int8_t y = 0;
        net::forward(x.data(), &y, nullptr);
        std::printf("%d\\n", static_cast<int>(y));
    }
}
""".replace("@N@", str(self.LIMIT))
        with tempfile.TemporaryDirectory() as d:
            tt.ti.emit_weights_header(os.path.join(d, "w.hpp"), "net", [layer])
            tt.cg.emit_model_header(os.path.join(d, "m.hpp"), "net", [layer], "w.hpp")
            src, exe = os.path.join(d, "m.cpp"), os.path.join(d, "m")
            with open(src, "w") as f:
                f.write(main)
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-I",
                            os.path.join(REPO, "cpp"), "-I", os.path.join(REPO, "cpp", "include"), src, "-o", exe],
                           check=True)
            out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
        sums = [spare + 127 * self.LIMIT * (v + 128) for v in (-128, 127, 0)]
        self.assertEqual([int(v) for v in out.split()], [min(127, (s + (1 << 23)) >> 24) for s in sums])


class MeanAccumulator(unittest.TestCase):
    """Runs without tensorflow: a generated Mean over a map whose sum can pass
    32 bits sums in int64_t. TFLite's own sum can overflow there, so the outputs
    are compared with the exact average."""

    DRIVER = """
#include "m.hpp"
#include <cstdio>
#include <vector>
template<typename T, typename Forward>
void runAll(long area, Forward forward)
{
    const long lo = -(1L << (8 * sizeof(T) - 1)), hi = -lo - 1;
    std::vector<T> x(area);
    for (int k = 0; k < 4; ++k)
    {
        for (long i = 0; i < area; ++i)
        {
            x[i] = static_cast<T>((k == 0) ? lo : ((k == 1) ? hi : ((k == 2) ? hi / 3 : ((i % 4) ? hi : lo))));
        }
        T y = 0;
        forward(x.data(), &y);
        std::printf("%d\\n", static_cast<int>(y));
    }
}
"""
    MAIN = """
int main()
{
    runAll<@T@>(@AREA@, [](const @T@* x, @T@* y) { net::forward(x, y, nullptr); });
}
"""
    BLOB_MAIN = """
alignas(4) const uint8_t kBlob[] = {@BLOB@};
static net::ModelParams params;
int main()
{
    if (net::bindWeights(kBlob, sizeof(kBlob), params) != tinymind::WeightBlobStatus::Ok) return 1;
    runAll<@T@>(@AREA@, [](const @T@* x, @T@* y) { net::forward(params, x, y, nullptr); });
}
"""

    @staticmethod
    def record(bits, h, w, zp, s_out, z_out):
        mult, shift = tt.mean_requantizer(1.0, s_out, h * w)
        top = 1 << (bits - 1)
        return tt.ti.OnnxQuantizedLayer(
            op_type="Mean", name="mean", input_name="x", input_scale=1.0, input_zp=zp, output_name="y",
            output_scale=s_out, output_zp=z_out, multipliers=[mult], shifts=[shift],
            geometry={"InputHeight": h, "InputWidth": w, "InputChannels": 1}, sources=[-1],
            act_min=-top, act_max=top - 1, activation_bits=bits)

    def run_model(self, layer, bits, blob):
        with tempfile.TemporaryDirectory() as d:
            tt.ti.emit_weights_header(os.path.join(d, "w.hpp"), "net", [layer])
            gen = tt.cg.emit_model_header(os.path.join(d, "m.hpp"), "net", [layer], "w.hpp", activation_bits=bits,
                                          weights_blob=blob)
            with open(os.path.join(d, "m.hpp")) as f:
                header = f.read()
            main = self.MAIN
            if blob:
                main = self.BLOB_MAIN.replace("@BLOB@", ", ".join(str(b) for b in gen.blob.data))
            g = layer.geometry
            main = main.replace("@T@", f"int{bits}_t").replace("@AREA@", str(g["InputHeight"] * g["InputWidth"]))
            src, exe = os.path.join(d, "m.cpp"), os.path.join(d, "m")
            with open(src, "w") as f:
                f.write(self.DRIVER + main)
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-I",
                            os.path.join(REPO, "cpp"), "-I", os.path.join(REPO, "cpp", "include"), src, "-o", exe],
                           check=True)
            out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
        return header, [int(v) for v in out.split()]

    def test_large_maps(self):
        # The largest map an int32_t sum holds in each storage type, then
        # larger ones. An output scale of 1.5 leaves a multiplier that the
        # division by the area takes below 2^30.
        for bits, h, w, zp, z_out, blob, want in (
                (16, 256, 256, 0, 0, False, "int32_t"), (16, 1, 65537, 0, 0, False, "int64_t"),
                (16, 512, 511, 0, 0, False, "int64_t"),
                (8, 8421504, 1, -128, -128, False, "int32_t"), (8, 8421505, 1, -128, -128, False, "int64_t"),
                (8, 8421504, 1, 127, 127, True, "int32_t"), (8, 4096, 4095, 127, 127, True, "int64_t")):
            for s_out in (1.0, 1.5):
                with self.subTest(bits=bits, h=h, w=w, blob=blob, s_out=s_out):
                    header, got = self.run_model(self.record(bits, h, w, zp, s_out, z_out), bits, blob)
                    self.assertIn(f"{want} sum = 0;", header)
                    self.assertEqual("Requantizer<int64_t" in header, want == "int64_t")
                    area = h * w
                    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                    low = (area + 3) // 4       # how many of the mixed map's values are lo
                    means = [lo, hi, hi // 3, (low * lo + (area - low) * hi) / area]
                    for m, y in zip(means, got):
                        exact = min(max((m - zp) / s_out + z_out, lo), hi)
                        # Rounded to nearest, plus what a multiplier cut to 16
                        # bits is off by at int16's full scale.
                        bound = 0.51 if want == "int32_t" or bits == 8 else 1.01
                        self.assertLessEqual(abs(y - exact), bound, (m, y, exact))


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
class EndToEnd(unittest.TestCase):
    """The generated model.hpp computes TFLM's outputs bit for bit."""

    def check(self, model, seed, ops, float_io=False, n=48, **kwargs):
        blob = convert(model, seed=seed, int_io=not float_io)
        names = [o.op for o in fb.read_tflite(blob).operators]
        for op in ops:
            self.assertIn(op, names)
        qs = random_inputs(blob, n, seed)
        want = tflm_int8_outputs(blob, qs, float_io)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, gen = build_model(blob, d, f"m{seed}", **kwargs)
            got = run_exe(exe, qs)
        self.assertEqual(got.shape, want.shape)
        mismatches = int((got != want).sum())
        self.assertEqual(mismatches, 0, f"{mismatches} of {want.size} outputs differ from TFLM")
        self.assertGreater(len(np.unique(want)), 2, "outputs are degenerate; the test proves little")
        self.assertTrue(all(l.bias is not None for l in layers
                            if l.weight is not None
                            and l.op_type not in ("Mul", "Add", "Sub", "Maximum", "Minimum", "PRelu",
                                                   "BatchMatMul")),
                        # their constants are no weights
                        "a weight layer has no bias; the bias path is untested")
        return layers, gen

    def test_residual_cnn(self):
        layers, gen = self.check(residual_cnn(), 1, ["CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "MAX_POOL_2D",
                                                       "AVERAGE_POOL_2D", "RESHAPE", "FULLY_CONNECTED",
                                                       "SOFTMAX"])
        self.assertEqual((layers[0].act_min, layers[0].act_max), (layers[0].output_zp, 127))
        self.assertLess(gen.plan.arena_size, gen.plan.unshared_size)

    def test_fomo_per_cell_softmax(self):
        # The softmax runs over each cell's classes: 12 rows of 4, every
        # output equal to TFLM's.
        blob = convert(fomo_net(), seed=41)
        qs = random_inputs(blob, 48, 41)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, gen = build_model(blob, d, "fomo", fomo=3)
            got = run_exe(exe, qs)
            self.assertEqual(int((got != want).sum()), 0, "per-cell softmax outputs differ from TFLM")
            self.assertEqual(layers[-1].geometry, {"Rows": 12, "Height": 4, "Width": 3})
            with open(os.path.join(d, "fomo_model.hpp")) as f:
                text = f.read()
            self.assertIn("QSoftmaxFixedPoint1D<12, 4>", text)
            self.assertIn("typedef tinymind::QFomoDecoder<4, 3, 4, 3> ModelFomoDecoder;", text)
            # The decoder on TFLM's outputs, against the Python mirror.
            src = os.path.join(d, "fomo_decode.cpp")
            with open(src, "w") as f:
                f.write(FOMO_DRIVER.replace("@HEADER@", "fomo_model.hpp").replace("@NS@", "fomo"))
            dec = os.path.join(d, "fomo_decode")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0",
                            "-DTINYMIND_ENABLE_STD=0", "-I" + os.path.join(REPO, "cpp"),
                            "-I" + os.path.join(REPO, "cpp", "include"), "-I" + d, src, "-o", dec], check=True)
            stdin = "".join(" ".join(str(int(v)) for v in row) + "\n" for row in want)
            groups = 0
            multi = 0
            for threshold, min_cells, diagonals in ((-128, 1, 0), (-90, 1, 0), (-90, 1, 1), (-40, 2, 1),
                                                    (0, 1, 0)):
                out = subprocess.run([dec, str(threshold), str(min_cells), str(diagonals)], input=stdin,
                                     capture_output=True, text=True, check=True).stdout.split("\n")
                for row, line in zip(want, out):
                    found = tt.cg.fomo_decode(row, 4, 3, 4, threshold, min_cells, bool(diagonals), 3)
                    flat = [v for det in found for v in det]
                    self.assertEqual([int(v) for v in line.split()], flat, (threshold, min_cells, diagonals))
                    groups += len(found)
                    multi += sum(1 for det in found if det[2] > 1)
            self.assertGreater(multi, 20, "too few multi-cell groups; the test proves little")
            self.assertGreater(groups, 200)

    def test_fomo_refusals(self):
        blob = convert(residual_cnn(), seed=1)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "fomo= needs"):
                build_model(blob, d, "notfomo", fomo=3)
        blob = convert(fomo_net(), seed=41)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "more than one row"):
                build_model(blob, d, "fomou", uncertainty=True)

    def test_gap_sigmoid(self):
        self.check(gap_sigmoid(), 2, ["CONV_2D", "DEPTHWISE_CONV_2D", "MEAN", "FULLY_CONNECTED", "LOGISTIC"])

    def test_mlp_tanh_float_io(self):
        layers, _ = self.check(mlp_tanh(), 3, ["QUANTIZE", "FULLY_CONNECTED", "TANH", "DEQUANTIZE"],
                               float_io=True)
        self.assertEqual([l.op_type for l in layers], ["Dense", "Tanh", "Dense", "Dense"])

    def test_global_avgpool_relu(self):
        self.check(global_avgpool_relu(), 4, ["CONV_2D", "AVERAGE_POOL_2D", "FULLY_CONNECTED"])

    def test_clamp_is_emitted(self):
        # Converted models' fused-activation clamps coincide with the int8
        # range (the output grid starts at the clamp), so narrow one by hand:
        # the generated output must be TFLM's, clipped.
        blob = convert(mlp_tanh(), seed=6)
        qs = random_inputs(blob, 24, 6)
        want = tflm_int8_outputs(blob, qs, False)
        lo, hi = int(np.percentile(want, 25)), int(np.percentile(want, 75))

        def narrow(layers):
            layers[-1].act_min, layers[-1].act_max = lo, hi

        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "clamp", edit=narrow)
            got = run_exe(exe, qs)
            with open(os.path.join(d, "clamp_model.hpp")) as f:
                self.assertIn(f", {lo}, {hi}}}", f.read())
        self.assertTrue(lo < hi)
        np.testing.assert_array_equal(got, np.clip(want, lo, hi))

    def test_same_pooling(self):
        layers, gen = self.check(same_pooling(), 11, ["MAX_POOL_2D", "AVERAGE_POOL_2D"])
        pools = [l for l in layers if l.op_type in ("MaxPool", "AvgPool2D")]
        self.assertEqual(len(pools), 4)
        self.assertTrue(all(any(l.geometry.get(k, 0) for k in ("PadTop", "PadBottom", "PadLeft", "PadRight"))
                            for l in pools), "every pool is padded")
        # Blob mode carries the padded pools too.
        blob = convert(same_pooling(), seed=11)
        qs = random_inputs(blob, 16, 11)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "sameblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_mobilenet_v3_block(self):
        layers, gen = self.check(mobilenet_v3_block(), 12, ["HARD_SWISH", "MEAN", "MUL", "CONCATENATION"])
        kinds = [l.op_type for l in layers]
        self.assertIn("HardSwish", kinds)
        muls = [l for l in layers if l.op_type == "Mul"]
        self.assertTrue(any(l.weight is not None and l.geometry["BroadcastSize"] == 1 for l in muls),
                        "a MUL by a constant scalar")
        self.assertTrue(any(l.weight is None and 1 < l.geometry["BroadcastSize"] < l.geometry["Size"]
                            for l in muls), "a broadcast MUL")
        self.assertTrue(any(l.geometry["BroadcastSize"] == l.geometry["Size"] for l in muls),
                        "an element-wise MUL")
        concat = next(l for l in layers if l.op_type == "Concat")
        self.assertEqual(len(concat.sources), 3)
        # And as a weight blob.
        blob = convert(mobilenet_v3_block(), seed=12)
        qs = random_inputs(blob, 16, 12)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "mnv3blob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_broadcast_adds(self):
        layers, _ = self.check(broadcast_adds(), 13, ["ADD", "MEAN"])
        adds = [l for l in layers if l.op_type == "Add"]
        self.assertTrue(any(l.weight is None and l.geometry.get("BroadcastSize") == 6 for l in adds),
                        "a broadcast ADD")
        self.assertTrue(any(l.weight is not None and l.geometry.get("BroadcastSize") == 1 for l in adds),
                        "an ADD of a constant scalar")

    def test_eegnet_elu(self):
        """An EEGNet with its two ELUs, against TFLM, also as a weight blob
        (which carries the ELU tables)."""
        layers, gen = self.check(eegnet(), 18, ["CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "ELU", "QUANTIZE",
                                                "AVERAGE_POOL_2D", "FULLY_CONNECTED", "SOFTMAX"])
        self.assertEqual([l.op_type for l in layers],
                         ["Conv", "Conv", "Elu", "AvgPool2D", "DepthwiseConv", "Conv", "Elu", "AvgPool2D",
                          "Dense", "Softmax"])
        # The depthwise convolution has a depth multiplier of 2: 4 groups.
        self.assertEqual((layers[1].geometry["Groups"], layers[1].geometry["NumFilters"]), (4, 8))
        # Each ELU overwrites its input: one buffer for the pair.
        shared = [b.layers for b in gen.plan.buffers]
        for i in (2, 6):
            self.assertTrue(any(i - 1 in b and i in b for b in shared), shared)
        blob = convert(eegnet(), seed=18)
        qs = random_inputs(blob, 16, 18)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "eegblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, tflm_int8_outputs(blob, qs, False))

    def test_gelu(self):
        """GELU after a convolution (exact) and a dense layer (the tanh
        approximation), against TensorFlow Lite's reference kernels: TFLM
        has no GELU kernel and refuses the model."""
        L = tf.keras.layers
        x = L.Input((6, 6, 3))
        y = L.Conv2D(8, 3)(x)
        y = L.Lambda(lambda t: tf.nn.gelu(t, approximate=False))(y)
        y = L.Dense(12)(L.Flatten()(y))
        y = L.Lambda(lambda t: tf.nn.gelu(t, approximate=True))(y)
        model = tf.keras.Model(x, L.Dense(5)(y))
        blob = convert(model, seed=17)
        gelus = [o for o in fb.read_tflite(blob).operators if o.op == "GELU"]
        self.assertEqual([o.options["approximate"] for o in gelus], [False, True])
        with self.assertRaises(RuntimeError):
            tflm_runtime.Interpreter.from_bytes(blob)
        qs = random_inputs(blob, 32, 17)
        want = tflite_reference_int8_outputs(blob, qs)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, _ = build_model(blob, d, "gelu", rounding=DOUBLE_FLAG)
            got = run_exe(exe, qs)
            exe_b, _, _ = build_model(blob, d, "gelublob", rounding=DOUBLE_FLAG, weights_blob=True)
            got_b = run_exe(exe_b, qs)
        self.assertEqual([l.op_type for l in layers if l.op_type == "Gelu"], ["Gelu", "Gelu"])
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got_b, want)
        self.assertGreater(len(np.unique(want)), 2)

    def test_elementwise_ops(self):
        layers, _ = self.check(elementwise_ops(), 21, ["SUB", "MAXIMUM", "MINIMUM", "LEAKY_RELU", "PRELU",
                                                         "PAD", "REDUCE_MAX"])
        kinds = [l.op_type for l in layers]
        for kind in ("Sub", "Maximum", "Minimum", "LeakyRelu", "PRelu", "Pad", "ReduceMax"):
            self.assertIn(kind, kinds)
        subs = [l for l in layers if l.op_type == "Sub"]
        self.assertTrue(any(l.geometry.get("Reversed") for l in subs), "a SUB whose broadcast operand is first")
        self.assertTrue(any(l.geometry["BroadcastSize"] == l.geometry["Size"] for l in subs), "an element-wise SUB")
        pads = [l.geometry for l in layers if l.op_type == "Pad"]
        self.assertTrue(any(g["PadChannelFront"] or g["PadChannelBack"] for g in pads), "a channel pad")
        self.assertTrue(any(g["PadTop"] != g["PadBottom"] for g in pads), "an uneven spatial pad")
        blob = convert(elementwise_ops(), seed=21)
        qs = random_inputs(blob, 16, 21)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            if SINGLE:
                # Its LEAKY_RELU table depends on the rounding, and a blob
                # holds the double one: the build is refused.
                with self.assertRaises(subprocess.CalledProcessError) as refused:
                    build_model(blob, d, "eltblob", weights_blob=True, stderr=subprocess.PIPE)
                self.assertIn(b"holds constants for double rounding", refused.exception.stderr)
                return
            exe, _, _ = build_model(blob, d, "eltblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_constant_operands_and_argmax(self):
        layers, gen = self.check(constant_operands(), 22, ["SUB", "MAXIMUM", "LEAKY_RELU", "PRELU",
                                                             "REDUCE_MAX", "ARG_MAX"], n=96)
        self.assertEqual(layers[-1].op_type, "ArgMax")
        self.assertTrue(any(l.op_type == "Sub" and l.weight is not None and l.geometry["BroadcastSize"] == 4
                            for l in layers), "a SUB of a constant channel vector")
        self.assertTrue(any(l.op_type == "Maximum" and l.weight is not None and l.geometry["BroadcastSize"] == 1
                            for l in layers), "a MAXIMUM by a constant scalar")
        prelu = next(l for l in layers if l.op_type == "PRelu")
        self.assertEqual(prelu.geometry["BroadcastSize"], prelu.geometry["Size"])
        reduce = next(l for l in layers if l.op_type == "ReduceMax")
        self.assertEqual(reduce.geometry["Inner"], 1)
        self.assertEqual(gen.output_size, 1)
        blob = convert(constant_operands(), seed=22)
        qs = random_inputs(blob, 16, 22)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "constblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_sequence_ops(self):
        for name, options in (("plain", {}), ("rows", {"row_stream": True}), ("blob", {"weights_blob": True})):
            with self.subTest(name):
                layers, _ = self.check(sequence_ops(), 26, ["FULLY_CONNECTED", "CONV_2D", "MEAN"], **options)
                self.assertEqual([l.op_type for l in layers], ["Conv", "Conv", "Mean", "Dense"])
                self.assertEqual(layers[0].geometry["InputHeight"], 16)
                self.assertEqual(layers[2].geometry, {"InputHeight": 14, "InputWidth": 1, "InputChannels": 6})

    def test_rows_are_not_streamed_through_a_reshape(self):
        """A Reshape moves no value, but the rows the next layer reads are
        others: a row-streamed stage ends there."""
        L = tf.keras.layers
        for shape in ((3, 8, 4), (24, 1, 4)):
            x = L.Input((6, 4, 2), batch_size=1)
            y = L.Conv2D(3, 1)(L.Reshape(shape)(L.Conv2D(4, 1)(L.Conv2D(3, 1)(x))))
            model = tf.keras.Model(x, L.Dense(3)(L.Flatten()(y)))
            self.check(model, 34, ["RESHAPE"], row_stream=True)
            self.check(model, 34, ["RESHAPE"], row_stream=2)
            with self.assertRaisesRegex(ValueError, "only the first 2 layers form a chain"):
                self.check(model, 34, ["RESHAPE"], row_stream=3)

    def test_mean_over_leading_axes(self):
        L = tf.keras.layers
        for axes, rows, channels in (([1], 6, 20), ([1, 2, 3], 120, 1)):
            x = L.Input((6, 5, 4), batch_size=1)
            y = L.Lambda(lambda t, a=axes: tf.reduce_mean(t, axis=a))(L.Conv2D(4, 3, padding="same")(x))
            layers, _ = self.check(tf.keras.Model(x, y), 27, ["MEAN"])
            self.assertEqual(layers[-1].geometry, {"InputHeight": rows, "InputWidth": 1, "InputChannels": channels})
        x = L.Input((6, 5, 4), batch_size=1)
        y = L.Lambda(lambda t: tf.reduce_mean(t, axis=3))(L.Conv2D(4, 3, padding="same")(x))
        with self.assertRaisesRegex(ValueError, r"MEAN over axes \[3\]"):
            tt.parse_tflite_model(convert(tf.keras.Model(x, y)))

    def test_relu_forms(self):
        layers, _ = self.check(relu_forms(), 28, ["TANH", "RELU", "MAX_POOL_2D"])
        self.assertEqual([l.op_type for l in layers],
                         ["Conv", "Tanh", "Lookup", "Conv", "MaxPool", "Lookup", "Conv", "MaxPool", "Lookup"])

    def test_relu6_is_tflites(self):
        """TFLite Micro's RELU6 clamps the stored values without rescaling
        them to the output's grid; TensorFlow Lite's result is the right
        one."""
        L = tf.keras.layers
        x = L.Input((7, 6, 3), batch_size=1)
        blob = convert(tf.keras.Model(x, L.Conv2D(3, 1)(L.ReLU(6.0)(x))), seed=29, input_spread=5.0)
        self.assertIn("RELU6", [o.op for o in fb.read_tflite(blob).operators])
        qs = random_inputs(blob, 48, 29)
        layers = tt.parse_tflite_model(blob)
        s, z, out_s, out_z = (layers[0].input_scale, layers[0].input_zp, layers[0].output_scale, layers[0].output_zp)
        exact = np.clip((np.arange(-128, 128) - z) * s, 0, 6) / out_s + out_z
        self.assertLessEqual(np.abs(np.array(layers[0].lut) - exact).max(), 1.0)
        if not SINGLE:
            with tempfile.TemporaryDirectory() as d:
                exe, _, _ = build_model(blob, d, "relu6")
                np.testing.assert_array_equal(run_exe(exe, qs), tflite_reference_int8_outputs(blob, qs))

    def test_activation_first(self):
        """The input's size comes from the file: a table does not state it."""
        L = tf.keras.layers
        x = L.Input((6, 5, 4), batch_size=1)
        layers, gen = self.check(tf.keras.Model(x, L.Conv2D(2, 1)(L.Activation("tanh")(x))), 30, ["TANH"])
        self.assertEqual(gen.input_size, 120)

    def test_nearest_upsampling(self):
        """UpSampling2D is a TILE for each axis, which TFLite Micro does not
        have: the values are the input's, each one repeated."""
        L = tf.keras.layers
        x = L.Input((4, 3, 2), batch_size=1)
        for size in ((2, 3), (1, 2), (3, 1)):
            blob = convert(tf.keras.Model(x, L.UpSampling2D(size)(x)), seed=31)
            self.assertIn("TILE", [o.op for o in fb.read_tflite(blob).operators])
            qs = random_inputs(blob, 24, 31)
            with tempfile.TemporaryDirectory() as d:
                exe, _, _ = build_model(blob, d, "tile")
                got = run_exe(exe, qs)
            want = np.array(qs).reshape(-1, 4, 3, 2).repeat(size[0], axis=1).repeat(size[1], axis=2)
            np.testing.assert_array_equal(got, want.reshape(len(qs), -1))
        for times, first in (((1, 2, 2, 1), (4, 3, 2)), ((1, 1, 2, 1), (4, 3, 2))):
            x = L.Input(first, batch_size=1)
            with self.assertRaisesRegex(ValueError, "tiling"):
                tt.parse_tflite_model(convert(tf.keras.Model(x, L.Lambda(lambda t, n=times: tf.tile(t, n))(x))))

    def test_weights_blob_without_weights(self):
        """The generated header compiles with -Wextra -Werror although its
        params are empty."""
        L = tf.keras.layers
        x = L.Input((6, 6, 2), batch_size=1)
        self.check(tf.keras.Model(x, L.MaxPooling2D(2)(x)), 32, ["MAX_POOL_2D"], weights_blob=True)

    def test_constant_first(self):
        layers, _ = self.check(constant_first(), 25, ["SUB", "MAXIMUM", "MUL", "ADD"])
        size = 6 * 5 * 4
        for kind in ("Sub", "Maximum", "Mul", "Add"):
            layer = next(l for l in layers if l.op_type == kind)
            self.assertEqual((layer.geometry["Size"], layer.geometry["BroadcastSize"], layer.weight.size),
                             (size, size, size), kind)
        self.assertTrue(next(l for l in layers if l.op_type == "Sub").geometry["Reversed"])

        # The same constant minus one value for each map: it cannot be the
        # operand that is broadcast.
        L = tf.keras.layers
        k = tf.constant(np.linspace(-1.0, 1.5, 24).reshape(1, 3, 2, 4), tf.float32)
        x = L.Input((6, 5, 4))
        y = L.Lambda(lambda t: k - t)(L.GlobalAveragePooling2D(keepdims=True)(L.Conv2D(4, 3)(x)))
        with self.assertRaisesRegex(ValueError, "SUB of a constant with more values than the activation"):
            tt.parse_tflite_model(convert(tf.keras.Model(x, L.Dense(3)(L.Flatten()(y)))))

    def test_resize(self):
        layers, _ = self.check(resize_ops(), 23, ["RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"])
        modes = {(l.op_type, l.geometry["AlignCorners"], l.geometry["HalfPixelCenters"])
                 for l in layers if l.op_type.startswith("Resize")}
        for kind in ("ResizeNearest", "ResizeBilinear"):
            for flags in ((False, False), (True, False), (False, True)):
                self.assertIn((kind,) + flags, modes)
        first = next(l.geometry for l in layers if l.op_type == "ResizeNearest")
        self.assertEqual((first["InputHeight"], first["OutputHeight"]), (26, 22))
        rows = tt.cg.nearest_indices(26, 22, False, False)
        self.assertNotEqual(rows, [min(x * 26 // 22, 25) for x in range(22)],
                            "the float32 rows differ from the exact quotient")
        half = next(l.geometry for l in layers if l.op_type == "ResizeNearest" and l.geometry["HalfPixelCenters"])
        for i, o in ((half["InputHeight"], half["OutputHeight"]), (half["InputWidth"], half["OutputWidth"])):
            self.assertNotEqual(tt.cg.nearest_indices(i, o, False, True), tt.cg.nearest_indices(i, o, False, False),
                                "the half-pixel resize must read other pixels than one without the flag")
        blob = convert(resize_ops(), seed=23)
        qs = random_inputs(blob, 16, 23)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "resizeblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_split_transpose_batch_matmul(self):
        layers, _ = self.check(layout_ops(), 24, ["SPLIT", "SPLIT_V", "TRANSPOSE", "BATCH_MATMUL"])
        kinds = [l.op_type for l in layers]
        # Two pieces of the SPLIT and two of the SPLIT_V.
        self.assertEqual(kinds.count("Slice"), 4)
        mm = [l.geometry for l in layers if l.op_type == "BatchMatMul"]
        self.assertTrue(any(g["AdjX"] for g in mm) and any(g["AdjY"] for g in mm))
        self.assertTrue(any(g["RhsBroadcast"] for g in mm), "a right operand broadcast over the batch")
        self.assertTrue(any(l.op_type == "BatchMatMul" and l.weight is not None for l in layers),
                        "a constant right operand")
        blob = convert(layout_ops(), seed=24)
        qs = random_inputs(blob, 16, 24)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "layoutblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    @unittest.skipUnless(HAVE_TF_KERAS, "needs tf_keras")
    def test_lstm_double_rescales(self):
        """TFLM computes each gate's input and recurrent rescale from the
        float32 scales' product in double (tflite-micro #3274; before it the
        product was float32). Every multiplier differs between the two by a
        few units in 2^31, which changes an output only rarely, so an LSTM
        whose whole output sequence is the model's output is built twice,
        with the importer's multipliers and with the float32 ones, and run on
        10,000 inputs; on every input where the two builds differ, TFLM's
        output must equal the importer's."""
        K = tf_keras
        x = K.Input((20, 8), batch_size=1)
        blob = convert(K.Model(x, K.layers.LSTM(32, return_sequences=True)(x)), seed=31)
        m = fb.read_tflite(blob)
        op = next(o for o in m.operators if o.op == "UNIDIRECTIONAL_SEQUENCE_LSTM")
        s_x, s_h = (float(m.tensors[op.inputs[k]].scales[0]) for k in (0, 18))
        f = np.float32

        def rescales(dbl):
            im, ish, rm, rsh = [], [], [], []
            for g in range(4):
                for t, mults, shifts, s in ((op.inputs[1 + g], im, ish, s_x), (op.inputs[5 + g], rm, rsh, s_h)):
                    w = float(m.tensors[t].scales[0])
                    real = s * w / 2.0 ** -12 if dbl else float(f(s) * f(w)) / 2.0 ** -12
                    q, e = tt.quantize_multiplier_tflite(real)
                    mults.append(q)
                    shifts.append(-e)
            return im, ish, rm, rsh

        def float32_rescales(layers):
            g = next(l for l in layers if l.op_type == "LSTMSequence").geometry
            g["InputMultipliers"], g["InputShifts"], g["RecurrentMultipliers"], g["RecurrentShifts"] = rescales(False)

        g = next(l for l in tt.parse_tflite_model(blob) if l.op_type == "LSTMSequence").geometry
        self.assertEqual((g["InputMultipliers"], g["InputShifts"], g["RecurrentMultipliers"], g["RecurrentShifts"]),
                         rescales(True))
        self.assertNotEqual(rescales(True), rescales(False))
        qs = random_inputs(blob, 10000, 31)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "lstmdbl")
            got = run_exe(exe, qs)
            exe, _, _ = build_model(blob, d, "lstmf32", edit=float32_rescales)
            old = run_exe(exe, qs)
        rows = np.nonzero((got != old).any(axis=1))[0]
        self.assertGreater(len(rows), 0, "the float32 rescales change no output; the test proves nothing")
        want = tflm_int8_outputs(blob, [qs[i] for i in rows], False)
        np.testing.assert_array_equal(got[rows], want)
        self.assertFalse((old[rows] == want).all(), "TFLM agrees with the float32 rescales too")

    @unittest.skipUnless(HAVE_TF_KERAS, "needs tf_keras")
    def test_sequence_lstm(self):
        """Two stacked LSTMs and the slices between them, in both code
        forms, and again with a cell clip small enough to change outputs."""
        layers, _ = self.check(lstm_ops(), 30, ["UNIDIRECTIONAL_SEQUENCE_LSTM", "STRIDED_SLICE", "SLICE"])
        kinds = [l.op_type for l in layers]
        self.assertEqual(kinds.count("LSTMSequence"), 2)
        self.assertEqual(kinds.count("Slice"), 3)
        blob = convert(lstm_ops(), seed=30)
        qs = random_inputs(blob, 24, 30)
        unclipped = tflm_int8_outputs(blob, qs, False)

        def clip(m, sg, op):
            op.builtinOptions.cellClip = 0.25
        clipped = edit_lstm(blob, clip)
        want = tflm_int8_outputs(clipped, qs, False)
        self.assertGreater(int((want != unclipped).sum()), 0, "the clip changes no output; it proves nothing")
        with tempfile.TemporaryDirectory() as d:
            for tag, model, kw in (("lstmblob", blob, {"weights_blob": True}), ("lstmclip", clipped, {}),
                                   ("lstmclipblob", clipped, {"weights_blob": True})):
                exe, layers, _ = build_model(model, d, tag, **kw)
                got = run_exe(exe, qs)
                np.testing.assert_array_equal(got, unclipped if model is blob else want, tag)
        self.assertTrue(all(l.geometry["CellClip"] > 0 for l in layers if l.op_type == "LSTMSequence"))

    def test_transpose_canonical_form(self):
        """Dropping size-1 dimensions and merging adjacent ones changes no
        element of the transpose, for every permutation of five dimensions
        over shapes with and without 1s."""
        rng = np.random.default_rng(5)
        import itertools
        for shape in ([2, 3, 4, 5, 6], [1, 3, 1, 5, 2], [4, 1, 1, 1, 3]):
            x = rng.integers(-128, 128, size=shape)
            for perm in itertools.permutations(range(5)):
                dims, p = tt.transpose_canonical(shape, list(perm))
                self.assertLessEqual(len(dims), 5)
                got = np.transpose(x.reshape(dims), p).reshape(-1)
                np.testing.assert_array_equal(got, np.transpose(x, perm).reshape(-1), (shape, perm))

    def test_depth_multiplier_on_one_channel(self):
        """A depth multiplier over one input channel is imported as the plain
        convolution it is (it was imported as a depthwise layer with more
        outputs than channels, whose header failed to compile); 16x8 models
        refuse it with the other multipliers."""
        layers, _ = self.check(one_channel_multiplier(), 23, ["DEPTHWISE_CONV_2D"])
        self.assertEqual(layers[0].op_type, "Conv")
        self.assertEqual((layers[0].geometry["InputChannels"], layers[0].geometry["NumFilters"]), (1, 6))
        self.assertEqual(layers[1].op_type, "DepthwiseConv")
        blob = convert(one_channel_multiplier(), seed=23, sixteen=True)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "depth multiplier"):
                build_model(blob, d, "w23")

    def test_dilated_and_grouped_convolutions(self):
        """Dilated, grouped and depth-multiplier convolutions, against
        TensorFlow Lite's reference kernels (TFLM does not run the dilated
        ones, see tflite_reference_int8_outputs), and the grouped and
        depth-multiplier ones alone against TFLM too."""
        blob = convert(dilated_grouped(), seed=14)
        ops = [o.op for o in fb.read_tflite(blob).operators]
        self.assertIn("SPACE_TO_BATCH_ND", ops)
        qs = random_inputs(blob, 24, 14)
        want = tflite_reference_int8_outputs(blob, qs)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, _ = build_model(blob, d, "dg", rounding=DOUBLE_FLAG)
            got = run_exe(exe, qs)
            exe_b, _, _ = build_model(blob, d, "dgblob", rounding=DOUBLE_FLAG, weights_blob=True)
            got_b = run_exe(exe_b, qs)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got_b, want)
        self.assertGreater(len(np.unique(want)), 2)
        L = tf.keras.layers
        x = L.Input((7, 6, 4))
        y = L.Conv2D(6, 3, padding="same", groups=2)(x)
        y = L.DepthwiseConv2D(3, padding="same", depth_multiplier=2, activation="relu")(y)
        self.check(tf.keras.Model(x, L.Dense(4)(L.Flatten()(y))), 15, ["CONV_2D", "DEPTHWISE_CONV_2D"])
        general = [l for l in layers if "Groups" in l.geometry]
        kinds = {(l.geometry["DilationH"], l.geometry["DilationW"], l.geometry["Groups"]) for l in general}
        self.assertIn((2, 2, 1), kinds)              # dilated convolution
        self.assertIn((2, 3, 8), kinds)              # dilated depthwise convolution
        self.assertIn((1, 1, 2), kinds)              # grouped convolution
        self.assertIn((1, 1, 6), kinds)              # depth multiplier 2 over 6 channels

    def test_transposed_convolutions(self):
        layers, _ = self.check(transposed(), 16, ["TRANSPOSE_CONV"])
        shapes = [(l.geometry["OutputHeight"], l.geometry["OutputWidth"]) for l in layers
                  if l.op_type == "ConvTranspose"]
        self.assertEqual(shapes, [(10, 8), (20, 16), (22, 33)])
        blob = convert(transposed(), seed=16)
        qs = random_inputs(blob, 12, 16)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "tcblob", weights_blob=True)
            got = run_exe(exe, qs)
        np.testing.assert_array_equal(got, want)

    def test_input_read_twice(self):
        layers, _ = self.check(input_residual(), 10, ["CONV_2D", "ADD", "FULLY_CONNECTED"])
        self.assertEqual([i for i, l in enumerate(layers) if -1 in l.sources], [0, 1])

    def test_in_place_off(self):
        self.check(residual_cnn(), 5, ["ADD"], in_place=False, n=12)

    def test_overlapped_outputs(self):
        """Layers that write over their dying input give TFLM's outputs, in
        a smaller arena than with every buffer apart."""
        layers, gen = self.check(overlap_chain(), 21, ["CONV_2D", "MAX_POOL_2D", "AVERAGE_POOL_2D"])
        self.assertEqual({layers[i].op_type for i, _, _ in gen.overlapped}, {"Conv", "MaxPool", "AvgPool2D"})
        _, apart = self.check(overlap_chain(), 21, [], overlap=False, n=4)
        self.assertEqual(apart.overlapped, [])
        self.assertLess(gen.plan.arena_size, apart.plan.arena_size)
        self.assertLessEqual(gen.plan.lower_bound, gen.plan.arena_size)

    def test_one_output_row(self):
        """A convolution or pool with one output row overlaps its input a
        whole output row below it, as cpp/qoverlap.hpp asks: the planner once
        gave such a layer 0 bytes, and its model.hpp failed its own
        static_assert."""
        layers, gen = self.check(one_row_chain(), 32, ["CONV_2D", "MAX_POOL_2D", "AVERAGE_POOL_2D"])
        one_row = [l for l in layers if l.op_type in ("Conv", "MaxPool", "AvgPool2D")
                   and l.geometry["InputHeight"] - l.geometry["KernelHeight"] < l.geometry["StrideH"]
                   and not (l.geometry.get("PadTop", 0) or l.geometry.get("PadBottom", 0))]
        self.assertEqual({l.op_type for l in one_row}, {"Conv", "MaxPool", "AvgPool2D"})
        for l in one_row:
            self.assertGreater(tt.cg.overlap_displacement(l, 1), 0, l.name)
        self.assertTrue(gen.overlapped, "the chain must overlap some layer")

    def test_banded_overlap(self):
        """overlap="all" runs the depthwise and pointwise layers that overlap
        their input in bands of rows (QBanded) and still gives TFLM's outputs,
        in a smaller arena; a taller band needs more."""
        layers, conv = self.check(separable_chain(), 31, ["DEPTHWISE_CONV_2D", "CONV_2D"], n=8)
        self.assertEqual(conv.banded, {})
        _, gen = self.check(separable_chain(), 31, [], n=24, overlap="all")
        self.assertEqual({layers[i].op_type for i in gen.banded}, {"DepthwiseConv", "Conv"})
        self.assertTrue(set(gen.banded) <= {i for i, _, _ in gen.overlapped})
        self.assertLess(gen.plan.arena_size, conv.plan.arena_size)
        _, tall = self.check(separable_chain(), 31, [], n=8, overlap="all", overlap_band_rows=3)
        self.assertTrue(all(b == 3 for b in tall.banded.values()))
        self.assertLessEqual(gen.plan.arena_size, tall.plan.arena_size)
        with self.assertRaises(ValueError):
            self.check(separable_chain(), 31, [], n=2, overlap="banded")

    def test_banded_static_assert_catches_a_short_displacement(self):
        blob = convert(separable_chain(), seed=31)
        real = tt.cg.overlap_displacement

        def short(layer, elem, band_rows=None):
            d = real(layer, elem, band_rows)
            return None if d is None else (max(0, d - 96) if band_rows is not None else d)

        try:
            tt.cg.overlap_displacement = short
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(subprocess.CalledProcessError):
                    build_model(blob, d, "band", overlap="all")
                done = subprocess.run([GXX, "-std=c++14", "-fsyntax-only", "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG,
                                       "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                                       "-I" + os.path.join(REPO, "include"), "-I" + d,
                                       os.path.join(d, "band_driver.cpp")], capture_output=True, text=True)
        finally:
            tt.cg.overlap_displacement = real
        self.assertIn("may not write over its input this way", done.stderr)

    def test_overlap_static_assert_catches_a_short_displacement(self):
        """The generated static_assert must fail to compile when the planner
        puts an output closer to its input than the kernel allows."""
        blob = convert(overlap_chain(), seed=21)
        with tempfile.TemporaryDirectory() as d:
            build_model(blob, d, "gap")   # the control builds
        real = tt.cg.overlap_displacement
        try:
            tt.cg.overlap_displacement = lambda layer, elem: (None if real(layer, elem) is None
                                                              else max(0, real(layer, elem) - 64))
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(subprocess.CalledProcessError):
                    build_model(blob, d, "gap")
                done = subprocess.run([GXX, "-std=c++14", "-fsyntax-only", "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG,
                                       "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                                       "-I" + os.path.join(REPO, "include"), "-I" + d,
                                       os.path.join(d, "gap_driver.cpp")], capture_output=True, text=True)
        finally:
            tt.cg.overlap_displacement = real
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("may not write over its input this way", done.stderr)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
class Stateful(unittest.TestCase):
    """SVDF: TFLM keeps each SVDF's state in a variable tensor between
    Invoke() calls; the generated model keeps it in the caller's ModelState
    between forward() calls, and computes TFLM's outputs bit for bit over a
    whole stream of frames, except where TFLM's int8 state or int32 sum
    wraps: there it takes the nearest value that fits."""

    CASES = (
        ("svdf16", [("svdf", {"state_bits": 16})]),
        ("svdf8", [("svdf", {"state_bits": 8, "state_zp": -50})]),        # TFLM's int8 state wraps
        ("svdf8r1", [("svdf", {"state_bits": 8, "state_zp": 40, "rank": 1, "units": 7})]),
        ("svdf16r3", [("svdf", {"state_bits": 16, "rank": 3, "units": 4, "memory": 10})]),
        ("svdfchain", [("svdf", {"state_bits": 16, "units": 8}), ("fc", {"units": 10}),
                       ("svdf", {"state_bits": 8, "state_zp": -50, "units": 6, "memory": 4}), ("fc", {"units": 3})]),
    )

    # The streams on which TFLM wraps: int8 entries, and int16 states' time sums.
    TFLM_WRAPS = ("svdf8", "svdf8r1", "svdf16r3", "svdfchain")

    def test_streams_match_tflm(self):
        rng = np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as d:
            for seed, (tag, specs) in enumerate(self.CASES):
                blob = svdf_net(specs, seed=seed)
                frames = [rng.integers(-128, 128, 12) for _ in range(30)]
                want = tflm_stream(blob, frames)
                self.assertGreater(len({tuple(r) for r in want}), 20, f"{tag}: TFLM's outputs barely move")
                for form, kw in (("", {}), ("blob", {"weights_blob": True})):
                    exe, layers, gen = build_state_model(blob, d, tag + form, **kw)
                    self.assertTrue(gen.stateful)
                    got, again = run_state(exe, frames)
                    # The Python kernels are TFLM's where they wrap as TFLM does.
                    np.testing.assert_array_equal(stream_reference(layers, frames, True), want, tag)
                    expected = stream_reference(layers, frames, False)
                    self.assertEqual(not np.array_equal(expected, want), tag in self.TFLM_WRAPS, tag)
                    np.testing.assert_array_equal(got, expected, tag + form)
                    self.assertEqual(again, list(expected[0]), f"{tag}{form}: reset() does not restart the stream")
                self.assertEqual([l.op_type for l in layers],
                                 ["SVDF" if k == "svdf" else "Dense" for k, _ in specs])

    def test_double_rescales(self):
        """TFLM computes an SVDF's two rescales in double from the float32
        scales (tflite-micro #3274; before it the products and quotients were
        taken in float32). A bias whose output rescale rounds differently
        under the two, fed frames at the input's zero point (so the bias alone
        reaches the output), shows which one TFLM uses; the feature rescale is
        checked against the same double formula."""
        blob = svdf_net([("svdf", {"units": 2, "rank": 1, "memory": 3, "out_scale": 0.0037})], seed=3, inputs=4)
        T = fb.read_tflite(blob).tensors
        sx, sw, st, ss, sy = (float(T[k].scales[0]) for k in (0, 1, 2, 4, 5))
        f32 = np.float32
        single = tt.quantize_multiplier_tflite(float(f32(ss) * f32(st) / f32(sy)))
        double = tt.quantize_multiplier_tflite(ss * st / sy)
        self.assertNotEqual(single, double)
        mb = rescale
        b = next(b for b in range(1, 1 << 24) if mb(b, *single) != mb(b, *double))
        self.assertLess(abs(mb(b, *double)) + 20, 128)

        def bias(m, sg, op):
            m.buffers[sg.tensors[op.inputs[3]].buffer].data = np.frombuffer(
                np.array([b, -b], np.int32).tobytes(), np.uint8)
        blob = edit_ops(blob, schema.BuiltinOperator.SVDF, bias)
        layer = tt.parse_tflite_model(blob)[0]
        self.assertEqual((layer.multipliers[0], -layer.shifts[0]), double)
        self.assertEqual((layer.geometry["FeatureMultiplier"], -layer.geometry["FeatureShift"]),
                         tt.quantize_multiplier_tflite(sx * sw / ss))
        frames = [np.full(4, int(T[0].zero_points[0]))] * 3
        want = tflm_stream(blob, frames)
        self.assertEqual(list(want[0]), [mb(b, *double) - 20, mb(-b, *double) - 20])
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_state_model(blob, d, "svdfscale")
            got, _ = run_state(exe, frames)
        np.testing.assert_array_equal(got, want)

    def test_reader_and_state_layout(self):
        blob = svdf_net(self.CASES[-1][1])
        m = fb.read_tflite(blob)
        svdf = [o for o in m.operators if o.op == "SVDF"]
        self.assertEqual([o.options["rank"] for o in svdf], [2, 2])
        self.assertTrue(all(m.tensors[o.inputs[4]].is_variable for o in svdf))
        self.assertFalse(any(m.tensors[o.inputs[0]].is_variable for o in svdf))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.tflite")
            with open(path, "wb") as f:
                f.write(blob)
            tt.import_tflite_model_with_code(path, os.path.join(d, "w.hpp"), os.path.join(d, "m.hpp"), "s")
            with open(os.path.join(d, "m.hpp")) as f:
                text = f.read()
        self.assertIn("int16_t svdf0[96];", text)      # 8 units x rank 2 x memory 6
        self.assertIn("int8_t svdf2[48];", text)       # 6 units x rank 2 x memory 4
        self.assertIn("ModelState& state", text)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
class Streaming(unittest.TestCase):
    """A streaming model.hpp, fed one frame per step(), gives the newest frame
    of the whole-window model's output for the window ending at that frame,
    bit for bit, and the whole-window model gives TFLM's."""

    def check(self, blob, n_extra=40, seed=5, frames=None):
        with tempfile.TemporaryDirectory() as d:
            exe, gen_w, gen_s = build_stream(blob, d, "st")
            sp = gen_s.stream
            T, F, R = sp.frames[-1], sp.frame_size[-1], sp.receptive_frames
            if frames is None:
                rng = np.random.default_rng(seed)
                frames = [rng.integers(-128, 128, F) for _ in range(T + n_extra)]
            got, whole, hooks = run_stream(exe, frames)
            again, _, _ = run_stream(exe, frames, fill=0xC3)
        self.assertTrue(all(hooks), "step() called the hook out of order")
        np.testing.assert_array_equal(got, again, "the output depends on the state before reset()")
        self.assertEqual(len(whole), len(frames) - R + 1)
        mismatches = int((got[R - 1:] != whole).sum())
        self.assertEqual(mismatches, 0, f"{mismatches} of {whole.size} streamed outputs differ from the "
                                        "whole-window model")
        wins = [np.concatenate(frames[t - T + 1:t + 1]) for t in range(T - 1, len(frames))]
        want = tflm_int8_outputs(blob, wins, False)[:, -got.shape[1]:]
        mismatches = int((whole[T - R:] != want).sum())
        self.assertEqual(mismatches, 0, f"{mismatches} of {want.size} outputs differ from TFLM")
        return gen_w, gen_s, want

    def test_time_along_h(self):
        gen_w, gen_s, want = self.check(convert(stream_time_h(), seed=7))
        sp = gen_s.stream
        self.assertEqual(sp.time_axis, "H")
        self.assertEqual((sp.frames[-1], sp.frame_size[-1], sp.receptive_frames), (26, 15, 26))
        # conv0's output is read by windows of 3 and 5 frames.
        self.assertEqual(sp.history[0], 5)
        self.assertEqual(sorted(sp.window[i] for i in range(len(sp.window)) if i in (1, 3)), [3, 5])
        self.assertGreater(len(np.unique(want)), 50, "outputs are degenerate; the test proves little")
        self.assertLess(gen_s.plan.arena_size + sp.state_size, gen_w.plan.arena_size + 26 * 15)

    def test_time_along_w(self):
        _, gen_s, want = self.check(convert(stream_time_w(), seed=8))
        self.assertEqual(gen_s.stream.time_axis, "W")
        self.assertEqual(gen_s.stream.receptive_frames, 20)
        self.assertGreater(len(np.unique(want)), 50, "outputs are degenerate; the test proves little")

    def test_elu(self):
        _, gen_s, want = self.check(convert(stream_elu(), seed=10))
        self.assertEqual(gen_s.stream.receptive_frames, 20)
        self.assertGreater(len(np.unique(want)), 50, "outputs are degenerate; the test proves little")

    def test_sequence_output(self):
        # Output valid from the 5th frame on, 15 frames before a whole window.
        _, gen_s, want = self.check(convert(stream_sequence(), seed=9))
        self.assertEqual(gen_s.stream.receptive_frames, 5)
        self.assertEqual(gen_s.output_size, 3)
        self.assertGreater(len(np.unique(want)), 50, "outputs are degenerate; the test proves little")

    def refuses(self, model, pattern):
        blob = convert(model, seed=3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.tflite")
            with open(path, "wb") as f:
                f.write(blob)
            layers = tt.import_tflite_model(path, os.path.join(d, "w.hpp"), "r")
            with self.assertRaisesRegex(ValueError, pattern):
                tt.cg.emit_model_header(os.path.join(d, "m.hpp"), "r", layers, "w.hpp", streaming=True)

    def test_refusals(self):
        L = tf.keras.layers
        x = L.Input((12, 1, 3))
        self.refuses(tf.keras.Model(x, L.Conv2D(4, (3, 1), strides=(2, 1))(x)), "strides along time")
        x = L.Input((12, 1, 3))
        self.refuses(tf.keras.Model(x, L.Conv2D(4, (3, 1), padding="same")(x)), "pads along time")
        x = L.Input((12, 1, 3))
        self.refuses(tf.keras.Model(x, L.MaxPooling2D((2, 1))(x)), "strides along time")
        x = L.Input((1, 1, 6))
        self.refuses(tf.keras.Model(x, L.Conv2D(4, 1)(x)), "single frame")
        x = L.Input((6,))
        self.refuses(tf.keras.Model(x, L.Dense(4)(x)), "first layer")


# The MLPerf Tiny reference models (github.com/mlcommons/tiny, Apache 2.0,
# MLCommons), as benchmarks/framework_comparison_f411's `make mlperf-models`
# downloads and pins them. Not committed here; the test runs when they are
# present (in that cache, or in $TINYMIND_MLPERF_TFLITE_DIR).
MLPERF_MODELS = {
    "kws_ref_model.tflite": "aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae",
    "pretrainedResnet_quant.tflite": "3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415",
}
# The arenas the generated models need (the docs quote them).
MLPERF_ARENAS = {"kws_ref_model.tflite": 16000, "pretrainedResnet_quant.tflite": 33792}
MLPERF_ARENAS_ALL = {"kws_ref_model.tflite": 11840}   # overlap="all"
# The streaming wake word model (MLPerf Tiny v1.3), from the same commit.
MLPERF_STREAMING = ("str_ww_ref_model.tflite", "3af8550895ba7d5c584277102b5075c52dcfa63ba9d2b2240f37c4e6abd5dd2b")
MLPERF_DIR = os.environ.get("TINYMIND_MLPERF_TFLITE_DIR", os.path.join(
    REPO, "benchmarks", "framework_comparison_f411", "gen", "mlperf", "cache"))


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
@unittest.skipUnless(all(os.path.exists(os.path.join(MLPERF_DIR, f)) for f in MLPERF_MODELS),
                     "MLPerf Tiny models not downloaded (make -C benchmarks/framework_comparison_f411 mlperf-models)")
class MLPerfTinyModels(unittest.TestCase):
    """The MLPerf Tiny keyword-spotting DS-CNN and ResNet-8, imported with no
    hand-written code, compute TFLM's outputs bit for bit."""

    def test_reference_models(self):
        import hashlib
        for name, sha in MLPERF_MODELS.items():
            with open(os.path.join(MLPERF_DIR, name), "rb") as f:
                blob = f.read()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), sha, name)
            qs = random_inputs(blob, 16, 1)
            want = tflm_int8_outputs(blob, qs, False)
            with tempfile.TemporaryDirectory() as d:
                exe, layers, gen = build_model(blob, d, "mlperf")
                got = run_exe(exe, qs)
            self.assertEqual(int((got != want).sum()), 0, name)
            self.assertGreater(len(np.unique(want)), 10, name)
            # The arenas the docs quote. ResNet-8's convolutions write over
            # their dying inputs: 33,792 bytes, against 49,152 apart.
            self.assertEqual(gen.plan.arena_size, MLPERF_ARENAS[name], name)
            if name in MLPERF_ARENAS_ALL:
                # With the depthwise and pointwise layers banded as well.
                with tempfile.TemporaryDirectory() as d:
                    exe, _, every = build_model(blob, d, "mlperf", overlap="all")
                    got = run_exe(exe, qs)
                self.assertEqual(int((got != want).sum()), 0, name)
                self.assertEqual(every.plan.arena_size, MLPERF_ARENAS_ALL[name], name)

    def test_lut_compressed_resnet8(self):
        """ResNet-8 with its weights clustered to 16 values per channel and
        compressed by TFLite Micro's tool: bit-exact with TFLM running the
        compressed model, in exactly TFLM's compressed weight bytes, or in
        the plain model's arena with lut_palettes=False."""
        name = "pretrainedResnet_quant.tflite"
        with open(os.path.join(MLPERF_DIR, name), "rb") as f:
            blob, lut_bytes = lut_compress(builtin_opcodes(f.read()), 4)
        qs = random_inputs(blob, 16, 1)
        want = tflm_int8_outputs(blob, qs, False)
        self.assertGreater(len(np.unique(want)), 10)
        for palettes, weight_bytes, arena in ((True, 44056, 49152), (False, 77360, 33792)):
            with tempfile.TemporaryDirectory() as d:
                exe, layers, gen = build_model(blob, d, "lut", lut_palettes=palettes)
                got = run_exe(exe, qs)
            self.assertEqual(int((got != want).sum()), 0, palettes)
            self.assertEqual((gen.weight_bytes, gen.plan.arena_size), (weight_bytes, arena), palettes)
            self.assertEqual(len(gen.palette_layers), 10 if palettes else 0)
        self.assertEqual(lut_bytes, 44056)

    @unittest.skipUnless(os.path.exists(os.path.join(MLPERF_DIR, MLPERF_STREAMING[0])),
                         "streaming wake word model not downloaded")
    def test_streaming_wakeword(self):
        """The reference firmware reruns the whole 30-frame window every 32 ms;
        streamed, each frame is one step(), with the same outputs."""
        import hashlib
        name, sha = MLPERF_STREAMING
        with open(os.path.join(MLPERF_DIR, name), "rb") as f:
            blob = f.read()
        self.assertEqual(hashlib.sha256(blob).hexdigest(), sha, name)
        # Quiet frames (low log-mel energies) keep the softmax off its rails:
        # uniform frames saturate it.
        rng = np.random.default_rng(11)
        frames = [rng.integers(-128, -60, 40) for _ in range(90)]
        gen_w, gen_s, want = Streaming.check(self, blob, frames=frames)
        sp = gen_s.stream
        self.assertEqual((sp.frames[-1], sp.frame_size[-1], sp.receptive_frames), (30, 40, 30))
        self.assertEqual(gen_s.weight_bytes, gen_w.weight_bytes)
        self.assertGreater(len(np.unique(want)), 10, name)


TFLM_DIR = os.environ.get("TINYMIND_TFLM_DIR", os.path.join(os.path.dirname(REPO), "mcu-nn-bench", "tflite-micro"))
TFLM_SVDF_MODELS = ("tensorflow/lite/micro/models/keyword_scrambled.tflite",
                    "tensorflow/lite/micro/models/keyword_scrambled_8bit.tflite")
TFLM_LSTM_MODELS = ("tensorflow/lite/micro/examples/mnist_lstm/trained_lstm_int8.tflite",
                    "third_party/xtensa/examples/micro_speech_lstm/micro_speech_lstm.tflite")


TFLM_PERSON_DETECT = "tensorflow/lite/micro/models/person_detect.tflite"


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
@unittest.skipUnless(os.path.exists(os.path.join(TFLM_DIR, TFLM_PERSON_DETECT)),
                     "a TensorFlow Lite Micro source tree (set TINYMIND_TFLM_DIR)")
class TflmPersonDetect(unittest.TestCase):
    """TFLM's person detection model (a MobileNet v1 over 96x96 grey images,
    whose first depthwise layer has a depth multiplier of 8 over its one
    input channel) computes TFLM's outputs bit for bit."""

    def test_person_detect(self):
        with open(os.path.join(TFLM_DIR, TFLM_PERSON_DETECT), "rb") as f:
            blob = f.read()
        qs = random_inputs(blob, 6, 5)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, gen = build_model(blob, d, "persondetect")
            got = run_exe(exe, qs)
            exe_all, _, every = build_model(blob, d, "persondetectall", overlap="all")
            got_all = run_exe(exe_all, qs)
            exe_rows, _, rows = build_model(blob, d, "persondetectrows", row_stream=True)
            got_rows = run_exe(exe_rows, qs)
        self.assertEqual(int((got != want).sum()), 0)
        self.assertEqual(int((got_all != want).sum()), 0)
        self.assertEqual(int((got_rows != want).sum()), 0)
        # Its first twelve layers row-streamed: the 48x48 and 24x24
        # activations live in windows of three rows or one.
        self.assertEqual(rows.row_stream, 12)
        self.assertEqual([rows.row_windows[j] for j in range(11)], [3, 1] * 5 + [3])
        self.assertEqual(rows.plan.arena_size, 17664)
        self.assertEqual((layers[0].op_type, layers[0].geometry["NumFilters"]), ("Conv", 8))
        self.assertEqual(gen.plan.arena_size, 55296)
        # With its depthwise and pointwise layers allowed to overlap too.
        self.assertTrue(every.banded)
        self.assertEqual(every.plan.arena_size, 46080)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
@unittest.skipUnless(all(os.path.exists(os.path.join(TFLM_DIR, f)) for f in TFLM_LSTM_MODELS),
                     "a TensorFlow Lite Micro source tree (set TINYMIND_TFLM_DIR)")
class TflmLstmModels(unittest.TestCase):
    """The trained int8 LSTMs TensorFlow Lite Micro ships (an MNIST row
    reader, with a cell clip, and an Xtensa keyword spotter), imported with
    no hand-written code, compute TFLM's outputs bit for bit."""

    def test_shipped_models(self):
        for name in TFLM_LSTM_MODELS:
            with open(os.path.join(TFLM_DIR, name), "rb") as f:
                blob = f.read()
            qs = random_inputs(blob, 12, 3)
            want = tflm_int8_outputs(blob, qs, False)
            with tempfile.TemporaryDirectory() as d:
                exe, layers, _ = build_model(blob, d, "tflmlstm")
                got = run_exe(exe, qs)
            self.assertIn("LSTMSequence", [l.op_type for l in layers], name)
            self.assertEqual(int((got != want).sum()), 0, name)
            self.assertGreater(len(np.unique(want)), 4, name)


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
@unittest.skipUnless(all(os.path.exists(os.path.join(TFLM_DIR, f)) for f in TFLM_SVDF_MODELS),
                     "a TensorFlow Lite Micro source tree (set TINYMIND_TFLM_DIR)")
class TflmSvdfModels(unittest.TestCase):
    """TFLM's keyword benchmark models (six SVDFs between fully connected
    layers, with int16 and with int8 states), cut where their int8 path ends
    (before the int16 softmax) and at each SVDF, match TFLM over a stream,
    except where TFLM's sums wrap, as they do on these random frames. The
    outputs there are those of stream_reference, which is TFLM's kernel when
    it wraps too."""

    @staticmethod
    def cut(blob, out_tensor):
        import flatbuffers
        m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
        g = m.subgraphs[0]

        def kind(op):
            oc = m.operatorCodes[op.opcodeIndex]
            return max(oc.builtinCode, oc.deprecatedBuiltinCode)
        ops = [op for op in g.operators if kind(op) in (schema.BuiltinOperator.SVDF,
                                                        schema.BuiltinOperator.FULLY_CONNECTED)]
        ops = ops[:next(k for k, op in enumerate(ops) if out_tensor in list(op.outputs)) + 1]
        g.operators = ops
        g.inputs = np.array([ops[0].inputs[0]], np.int32)
        g.outputs = np.array([out_tensor], np.int32)
        b = flatbuffers.Builder(1 << 20)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())

    def test_shipped_models(self):
        rng = np.random.default_rng(4)
        moving, wrapped = 0, 0
        with tempfile.TemporaryDirectory() as d:
            for name in TFLM_SVDF_MODELS:
                with open(os.path.join(TFLM_DIR, name), "rb") as f:
                    full = f.read()
                for out in (5, 13, 29, 42, 50):
                    blob = self.cut(full, out)
                    frames = [rng.integers(-128, 128, 96) for _ in range(24)]
                    want = tflm_stream(blob, frames)
                    exe, layers, _ = build_state_model(blob, d, f"kw{out}")
                    got, _ = run_state(exe, frames)
                    np.testing.assert_array_equal(stream_reference(layers, frames, True), want, f"{name} cut at {out}")
                    np.testing.assert_array_equal(got, stream_reference(layers, frames, False), f"{name} cut at {out}")
                    wrapped += int((got != want).sum())
                    moving += len({tuple(r) for r in want}) > 4
        self.assertGreaterEqual(moving, 4, "too few of the cut models' outputs move to prove anything")
        self.assertGreater(wrapped, 0)


UNCERTAINTY_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include "@HEADER@"

int main()
{
    typedef @NS@::ModelActivationType T;
    static T input[@NS@::kModelInputSize];
    static T output[@NS@::kModelOutputSize];
    alignas(@NS@::kModelArenaAlignment) static T arena[@NS@::kModelArenaSize > 0 ? @NS@::kModelArenaSize : 1];
    for (;;)
    {
        for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) { return 0; }
            input[i] = static_cast<T>(v);
        }
        @NS@::forward(input, output, arena);
        std::size_t predicted = 999;
        const unsigned score = @NS@::modelUncertainty(output, &predicted);
        for (std::size_t i = 0; i < @NS@::kModelOutputSize; ++i)
        {
            std::printf("%d ", static_cast<int>(output[i]));
        }
        std::printf("%u %u\n", score, static_cast<unsigned>(predicted));
    }
}
"""


@unittest.skipUnless(HAVE_STACK and GXX, "needs tensorflow, tflite-micro and g++")
class UncertaintyScores(unittest.TestCase):
    """uncertainty=True adds modelUncertainty(): the score of
    cpp/quncertainty.hpp for the model's output, computed here from TFLM's
    outputs by its definition."""

    def check(self, model, seed, sixteen, softmax):
        blob = convert(model, seed=seed, sixteen=sixteen)
        qs = random_inputs(blob, 48, seed)
        want = tflm_int8_outputs(blob, qs, False)
        tag = f"unc{seed}"
        with tempfile.TemporaryDirectory() as d:
            _, layers, _ = build_model(blob, d, tag, uncertainty=True)
            with open(os.path.join(d, f"{tag}_model.hpp")) as f:
                text = f.read()
            src = os.path.join(d, "unc_driver.cpp")
            with open(src, "w") as f:
                f.write(UNCERTAINTY_DRIVER.replace("@HEADER@", f"{tag}_model.hpp").replace("@NS@", tag))
            exe = os.path.join(d, "unc_driver")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0",
                            "-DTINYMIND_ENABLE_STD=0", "-I" + os.path.join(REPO, "cpp"),
                            "-I" + os.path.join(REPO, "cpp", "include"), "-I" + os.path.join(REPO, "include"),
                            "-I" + d, src, "-o", exe], check=True)
            got = run_exe(exe, qs)
        self.assertEqual(layers[-1].op_type == "Softmax", softmax)
        self.assertIn("qMaxProbUncertainty" if softmax else "qMarginUncertainty", text)
        outputs, scores, predicted = got[:, :-2], got[:, -2], got[:, -1]
        self.assertTrue(np.array_equal(outputs, want), "the outputs differ from TFLM")
        top = np.sort(want, axis=1)
        if softmax:
            expected = (32767 if sixteen else 127) - top[:, -1]
        else:
            expected = (65535 if sixteen else 255) - (top[:, -1] - top[:, -2])
        self.assertTrue(np.array_equal(scores, expected), f"scores {scores[:8]} != {expected[:8]}")
        self.assertTrue(np.array_equal(predicted, np.argmax(want, axis=1)))
        self.assertGreater(len(np.unique(scores)), 4, "the scores are degenerate; the test proves little")

    def test_softmax_output(self):
        self.check(residual_cnn(), 51, False, True)

    def test_logit_output(self):
        self.check(separable_chain(), 52, False, False)

    def test_sixteen_by_eight(self):
        self.check(residual_cnn(), 53, True, True)
        self.check(mlp_tanh(), 54, True, False)

    def test_refusals_and_default(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "uncertainty= needs an output of at least two class scores"):
                build_model(convert(constant_operands(), seed=55), d, "argmax", uncertainty=True)
            # Without the option the header is unchanged: no score function.
            build_model(convert(residual_cnn(), seed=56), d, "plain")
            with open(os.path.join(d, "plain_model.hpp")) as f:
                self.assertNotIn("quncertainty", f.read())


@unittest.skipUnless(HAVE_STACK and GXX, "needs tensorflow, tflite-micro and g++")
class ReconstructionErrors(unittest.TestCase):
    """reconstruction=True adds modelReconstructionError(): the root mean
    squared error between an autoencoder's input and its output, computed
    here from TFLM's outputs and the tensors' own grids by its definition."""

    def check(self, model, seed, sixteen, spread=1.0):
        blob = convert(model, seed=seed, sixteen=sixteen, input_spread=spread)
        qs = random_inputs(blob, 48, seed)
        want = tflm_int8_outputs(blob, qs, False)
        tag = f"rec{seed}"
        ns = "@NS@::modelReconstructionError(input, output)"
        with tempfile.TemporaryDirectory() as d:
            _, _, gen = build_model(blob, d, tag, reconstruction=True)
            src = os.path.join(d, "rec_driver.cpp")
            driver = UNCERTAINTY_DRIVER.replace("@NS@::modelUncertainty(output, &predicted)", ns)
            self.assertIn(ns, driver)
            with open(src, "w") as f:
                f.write(driver.replace("@HEADER@", f"{tag}_model.hpp").replace("@NS@", tag))
            exe = os.path.join(d, "rec_driver")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0",
                            "-DTINYMIND_ENABLE_STD=0", "-I" + os.path.join(REPO, "cpp"),
                            "-I" + os.path.join(REPO, "cpp", "include"), "-I" + os.path.join(REPO, "include"),
                            "-I" + d, src, "-o", exe], check=True)
            got = run_exe(exe, qs)
        outputs, scores = got[:, :-2], got[:, -2]
        self.assertTrue(np.array_equal(outputs, want), "the outputs differ from TFLM")
        interp = tf.lite.Interpreter(model_content=blob)
        (s_in, z_in), (s_out, z_out) = (interp.get_input_details()[0]["quantization"],
                                        interp.get_output_details()[0]["quantization"])
        x = (np.array(qs).reshape(len(qs), -1).astype(np.float64) - z_in) * s_in
        y = (want.astype(np.float64) - z_out) * s_out
        unit = 1.0 if sixteen else 256.0
        expected = np.minimum(65535.0, unit * np.sqrt(((x - y) ** 2).mean(axis=1)) / s_out)
        worst = np.abs(scores - expected).max()
        self.assertLessEqual(worst, 1.6 if sixteen else 9.1, f"scores {scores[:8]} != {expected[:8]}")
        self.assertGreater(len(np.unique(scores)), 40, "the scores are degenerate; the test proves little")
        self.assertLess(scores.max(), 65535, "the scores saturate; the test proves little")
        self.assertNotAlmostEqual(s_in / s_out, 1.0, places=3, msg="equal grids do not test the rescale")
        # The host's mirror, bit for bit.
        mirror, _ = tt.cg.reconstruction_scores(np.array(qs).reshape(len(qs), -1), want, *gen.reconstruction,
                                                activation_bits=16 if sixteen else 8)
        self.assertTrue(np.array_equal(mirror, scores))

    def test_dense(self):
        self.check(dense_autoencoder(), 61, False)

    def test_maps(self):
        # Inputs of about the sigmoid's range, as it needs to copy them.
        self.check(conv_autoencoder(), 62, False, spread=0.25)

    def test_sixteen_by_eight(self):
        self.check(dense_autoencoder(), 63, True)

    def test_refusals_and_default(self):
        with tempfile.TemporaryDirectory() as d:
            for model, seed, pattern in ((mlp_tanh(), 64, "an output of the input's shape, not 4 for an input of 16"),
                                         (residual_cnn(), 65, "not a model that ends in a Softmax"),
                                         (constant_operands(), 66, "not a model that ends in a ArgMax")):
                with self.assertRaisesRegex(ValueError, pattern):
                    build_model(convert(model, seed=seed), d, f"refused{seed}", reconstruction=True)
            # As many values, in another shape.
            L = tf.keras.layers
            x = L.Input((6, 4, 2))
            turned = tf.keras.Model(x, L.Conv2D(4, 1)(L.AveragePooling2D((1, 2))(x)))
            with self.assertRaisesRegex(ValueError, r"not \(6, 2, 4\) for an input of \(6, 4, 2\)"):
                build_model(convert(turned, seed=67), d, "turned", reconstruction=True)
            blob = convert(dense_autoencoder(), seed=68)
            with self.assertRaisesRegex(ValueError, "excludes streaming and weights_blob"):
                build_model(blob, d, "blobbed", reconstruction=True, weights_blob=True)
            # Without the option the header is unchanged: no score function.
            build_model(blob, d, "plain")
            with open(os.path.join(d, "plain_model.hpp")) as f:
                self.assertNotIn("econstruction", f.read())


@unittest.skipUnless(HAVE_STACK and GXX, "needs tensorflow, tflite-micro and g++")
class SixteenByEight(unittest.TestCase):
    """16x8 models (int16 activations, int8 weights) compute TFLM's outputs
    bit for bit, on the same models the int8 tests use."""

    def check(self, model, seed, ops, float_io=False, n=32, int32_bias=False, **kwargs):
        blob = convert(model, seed=seed, int_io=not float_io, sixteen=True, int32_bias=int32_bias)
        m = fb.read_tflite(blob)
        names = [o.op for o in m.operators]
        for op in ops:
            self.assertIn(op, names)
        self.assertTrue(any(t.type == fb.INT16 for t in m.tensors))
        qs = random_inputs(blob, n, seed)
        want = tflm_int8_outputs(blob, qs, float_io)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, gen = build_model(blob, d, f"w{seed}", **kwargs)
            got = run_exe(exe, qs)
        self.assertTrue(all(l.activation_bits == 16 for l in layers))
        self.assertEqual(got.shape, want.shape)
        mismatches = int((got != want).sum())
        self.assertEqual(mismatches, 0, f"{mismatches} of {want.size} outputs differ from TFLM")
        self.assertGreater(len(np.unique(want)), 2, "outputs are degenerate; the test proves little")
        bias_type = np.int32 if int32_bias else np.int64
        for l in layers:
            if l.weight is not None:
                self.assertIsNotNone(l.bias, "a weight layer has no bias; the bias path is untested")
                self.assertEqual(l.bias.dtype, bias_type)
        return layers, gen

    def test_residual_cnn(self):
        layers, gen = self.check(residual_cnn(), 21, ["CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "MAX_POOL_2D",
                                                        "AVERAGE_POOL_2D", "FULLY_CONNECTED", "SOFTMAX"])
        # The fused RELU clamps at the int16 zero point.
        self.assertEqual((layers[0].act_min, layers[0].act_max), (0, 32767))
        self.assertLess(gen.plan.arena_size, gen.plan.unshared_size)

    def test_gap_sigmoid(self):
        self.check(gap_sigmoid(), 22, ["CONV_2D", "DEPTHWISE_CONV_2D", "MEAN", "FULLY_CONNECTED", "LOGISTIC"])

    def test_mlp_tanh_float_io(self):
        layers, _ = self.check(mlp_tanh(), 23, ["QUANTIZE", "FULLY_CONNECTED", "TANH", "DEQUANTIZE"],
                               float_io=True)
        self.assertEqual([l.op_type for l in layers], ["Dense", "Tanh", "Dense", "Dense"])

    def test_global_avgpool_relu(self):
        self.check(global_avgpool_relu(), 24, ["CONV_2D", "AVERAGE_POOL_2D", "FULLY_CONNECTED"])

    def test_same_pooling(self):
        self.check(same_pooling(), 25, ["MAX_POOL_2D", "AVERAGE_POOL_2D"])

    def test_int32_biases(self):
        # With int32 biases TFLM accumulates and requantizes in 32 bits.
        self.check(global_avgpool_relu(), 26, ["CONV_2D", "FULLY_CONNECTED"], int32_bias=True)
        self.check(same_pooling(), 27, ["CONV_2D", "FULLY_CONNECTED"], int32_bias=True)
        # TFLM reads an int16 depthwise convolution's int32 bias as int64, so
        # its results are undefined and the importer refuses the model.
        with self.assertRaisesRegex(ValueError, "reads the int32 bias of an int16 depthwise"):
            tt.parse_tflite_model(convert(gap_sigmoid(), seed=27, sixteen=True, int32_bias=True))

    def test_clamp_is_emitted(self):
        blob = convert(mlp_tanh(), seed=28, sixteen=True)
        qs = random_inputs(blob, 16, 28)
        want = tflm_int8_outputs(blob, qs, False)
        lo, hi = int(np.percentile(want, 25)), int(np.percentile(want, 75))

        def narrow(layers):
            layers[-1].act_min, layers[-1].act_max = lo, hi

        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "clamp16", edit=narrow, activation_bits=16)
            got = run_exe(exe, qs)
        self.assertTrue(np.array_equal(got, np.clip(want, lo, hi)))
        self.assertGreater(int((want != np.clip(want, lo, hi)).sum()), 0)

    def test_softmax_uses_tflm_tables(self):
        # TFLM builds the int16 softmax's reciprocal table in float, two
        # entries apart from TensorFlow Lite's. Rows on which the two runtimes
        # disagree must come out as TFLM's.
        inp = tf.keras.Input(shape=(10,))
        blob = convert(tf.keras.Model(inp, tf.keras.layers.Softmax()(tf.keras.layers.Dense(10)(inp))), seed=30,
                       sixteen=True, input_spread=6.0)
        lite = tf.lite.Interpreter(model_content=blob,
                                   experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        lite.allocate_tensors()
        i_d, o_d = lite.get_input_details()[0], lite.get_output_details()[0]
        micro = tflm_runtime.Interpreter.from_bytes(blob)
        rng = np.random.default_rng(30)
        rows, want = [], []
        for _ in range(20000):
            x = rng.integers(-32768, 32768, 10).astype(np.int16)
            micro.set_input(x.reshape(1, 10), 0)
            micro.invoke()
            y = np.array(micro.get_output(0)).reshape(-1)
            lite.set_tensor(i_d["index"], x.reshape(1, 10))
            lite.invoke()
            if not np.array_equal(y, lite.get_tensor(o_d["index"]).reshape(-1)):
                rows.append(x.astype(np.int64))
                want.append(y.astype(np.int64))
                if len(rows) == 8:
                    break
        self.assertGreater(len(rows), 0, "no row reached the entries the tables disagree on")
        with tempfile.TemporaryDirectory() as d:
            exe, _, _ = build_model(blob, d, "softmax16")
            got = run_exe(exe, rows)
        self.assertTrue(np.array_equal(got, np.array(want)))

    def test_sigmoid_tanh_params_every_input(self):
        # The Python mirror of qSigmoidInt16 / qTanhInt16 equals TFLM for
        # every int16 input, at a general and at a power-of-two scale.
        for kind, peak in (("sigmoid", 5.0), ("sigmoid", 32767.0 / 4096.0), ("tanh", 3.0),
                           ("tanh", 32767.0 / 2048.0)):
            inp = tf.keras.Input(shape=(256,))
            fn = tf.keras.activations.sigmoid if kind == "sigmoid" else tf.keras.activations.tanh
            model = tf.keras.Model(inp, tf.keras.layers.Activation(fn)(inp))
            rng = np.random.default_rng(3)

            def representative():
                yield [np.full((1, 256), peak, dtype=np.float32)]
                for _ in range(8):
                    yield [np.clip(rng.normal(0, peak / 3, (1, 256)), -peak, peak).astype(np.float32)]

            c = tf.lite.TFLiteConverter.from_keras_model(model)
            c.optimizations = [tf.lite.Optimize.DEFAULT]
            c.representative_dataset = representative
            c.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
            c.inference_input_type = tf.int16
            c.inference_output_type = tf.int16
            blob = c.convert()
            layers = tt.parse_tflite_model(blob)
            self.assertEqual(len(layers), 1)
            mult, shift = layers[0].multipliers[0], layers[0].shifts[0]
            xs = np.arange(-32768, 32768, dtype=np.int64)
            want = np.concatenate([tflm_run(blob, xs[k:k + 256].astype(np.int16).reshape(1, 256)).reshape(-1)
                                   for k in range(0, xs.size, 256)])
            got = np.array([tt.sigmoid16_reference(int(x), mult, shift, kind == "tanh") for x in xs])
            self.assertEqual(int((got != want).sum()), 0, f"{kind} at +/-{peak}")

    def test_refusals(self):
        L = tf.keras.layers
        x = L.Input((6, 6, 4))
        cases = [
            (tf.keras.Model(x, L.Multiply()([L.Conv2D(4, 1)(x), L.Conv2D(4, 1)(x)])), "MUL is not supported in a 16x8"),
            # Both operands on one grid, so the converter adds no QUANTIZE.
            (tf.keras.Model(x, L.Concatenate()([x, x])),
             "CONCATENATION is not supported in a 16x8"),
            (tf.keras.Model(x, L.Conv2D(4, 3, dilation_rate=2)(x)), "dilated or grouped"),
            (tf.keras.Model(x, L.Conv2D(4, 3, groups=2)(x)), "dilated or grouped"),
            (tf.keras.Model(x, L.Conv2DTranspose(4, 3, strides=2)(x)), "TRANSPOSE_CONV is not supported in a 16x8"),
            (tf.keras.Model(x, L.Activation("gelu")(L.Conv2D(4, 1)(x))), "GELU is not supported in a 16x8"),
        ]
        for model, pattern in cases:
            with self.assertRaisesRegex(ValueError, pattern):
                tt.parse_tflite_model(convert(model, sixteen=True))
        # The int8-only code generation options refuse a 16x8 model's records.
        blob = convert(mlp_tanh(), seed=29, sixteen=True)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.tflite")
            with open(path, "wb") as f:
                f.write(blob)
            for opts in ({"int4_dense": True}, {"palette_bits": 3}, {"weights_blob": True}, {"streaming": True}):
                with self.assertRaises(ValueError, msg=str(opts)):
                    tt.import_tflite_model_with_code(path, os.path.join(d, "w.hpp"), os.path.join(d, "m.hpp"),
                                                     "m", **opts)
            layers = tt.import_tflite_model(path, os.path.join(d, "w.hpp"), "m")
            with self.assertRaisesRegex(ValueError, "activation_bits=16"):
                tt.cg.emit_model_header(os.path.join(d, "m.hpp"), "m", layers, "w.hpp")


DETECTION_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "@HEADER@"

namespace
{
    uint32_t bitsOf(float v)
    {
        uint32_t b;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }

    bool same(const @NS@::ModelDetections& a, const @NS@::ModelDetections& b)
    {
        return a.count == b.count && std::memcmp(a.boxes, b.boxes, sizeof(a.boxes)) == 0 &&
               std::memcmp(a.classes, b.classes, sizeof(a.classes)) == 0 &&
               std::memcmp(a.scores, b.scores, sizeof(a.scores)) == 0;
    }
}

// One input per line; prints the count, then each detection's box (four
// float bit patterns), class and score bits. forwardLayer() over every layer
// must give the same detections.
int main()
{
    alignas(@NS@::kModelArenaAlignment) static int8_t arena[@NS@::kModelArenaSize + 1];
    static int8_t input[@NS@::kModelInputSize];
    for (;;)
    {
        for (std::size_t i = 0; i < @NS@::kModelInputSize; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1)
            {
                return 0;
            }
            input[i] = static_cast<int8_t>(v);
        }
        @NS@::ModelDetections out;
        @NS@::ModelDetections layered;
        @NS@::forward(input, out, arena);
        for (std::size_t layer = 0; layer < @NS@::kModelLayerCount; ++layer)
        {
            @NS@::forwardLayer(layer, input, layered, arena);
        }
        if (!same(out, layered))
        {
            return 4;
        }
        std::printf("%u", static_cast<unsigned>(out.count));
        for (std::size_t k = 0; k < out.count; ++k)
        {
            std::printf(" %u %u %u %u %d %u", bitsOf(out.boxes[k].ymin), bitsOf(out.boxes[k].xmin),
                        bitsOf(out.boxes[k].ymax), bitsOf(out.boxes[k].xmax), static_cast<int>(out.classes[k]),
                        bitsOf(out.scores[k]));
        }
        std::printf("\n");
    }
}
"""


def ssd_like(maps=1, classes=3, background=True, per_cell=2, logit_scale=0.1):
    """A two-head detector: a trunk, then per feature map a box head (per_cell
    anchors x 4 encodings per cell) and a class head, reshaped to [1, anchors,
    ...] and joined along the anchors, the class scores through a sigmoid.
    logit_scale (a MUL by a constant) keeps the random class logits from
    saturating every score."""
    L = tf.keras.layers
    cb = classes + (1 if background else 0)
    x = L.Input((12, 12, 3))
    y = L.Conv2D(8, 3, padding="same", activation="relu")(x)
    boxes, scores, sizes = [], [], []
    for k in range(maps):
        if k:
            y = L.MaxPooling2D(2)(y)
        f = L.Conv2D(8, 3, padding="same", activation="relu")(y)
        boxes.append(L.Reshape((-1, 4))(L.Conv2D(per_cell * 4, 1)(f)))
        scores.append(L.Reshape((-1, cb))(L.Conv2D(per_cell * cb, 1)(f)))
        sizes.append(12 // (2 ** k))
    if maps > 1:
        b, c = L.Concatenate(axis=1)(boxes), L.Concatenate(axis=1)(scores)
    else:
        b, c = boxes[0], scores[0]
    return tf.keras.Model(x, [b, L.Activation("sigmoid")(L.Rescaling(logit_scale)(c))]), sizes


def grid_anchors(sizes, per_cell):
    """Center-size anchors (y, x, h, w), per_cell per cell of each map in
    NHWC order, as the heads lay them out."""
    out = []
    for side in sizes:
        for r in range(side):
            for c in range(side):
                for a in range(per_cell):
                    s = (1.5 + a) / side
                    out.append(((r + 0.5) / side, (c + 0.5) / side, s, s * (1.0 + 0.5 * a)))
    return np.array(out, np.float32)


def graft_detection(blob, anchors, **options):
    """Append TFLite_Detection_PostProcess to a converted two-head model: a
    DEQUANTIZE per int8 head, a constant float anchor tensor and the custom
    operator with its flexbuffer options, writing the model's four outputs."""
    import flatbuffers
    from flatbuffers import flexbuffers
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
    sg = m.subgraphs[0]
    # The class head is the one the sigmoid (LOGISTIC) writes; boxes first.
    logistic = [k for k, oc in enumerate(m.operatorCodes)
                if max(oc.builtinCode, oc.deprecatedBuiltinCode) == schema.BuiltinOperator.LOGISTIC]
    scored = {op.outputs[0] for op in sg.operators if op.opcodeIndex in logistic}
    heads = sorted(sg.outputs, key=lambda t: t in scored)
    assert len(heads) == 2 and heads[1] in scored and heads[0] not in scored
    n = int(sg.tensors[heads[0]].shape[1])
    max_det = options["max_detections"]

    def buf(data=None):
        b = schema.BufferT()
        if data is not None:
            b.data = list(np.frombuffer(data, np.uint8))
        m.buffers.append(b)
        return len(m.buffers) - 1

    def tensor(name, shape, ttype, data=None):
        t = schema.TensorT()
        t.name, t.shape, t.type, t.buffer = name.encode(), list(shape), ttype, buf(data)
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def opcode(builtin, custom=None):
        for k, oc in enumerate(m.operatorCodes):
            if max(oc.builtinCode, oc.deprecatedBuiltinCode) == builtin and (custom is None or
                                                                            oc.customCode == custom.encode()):
                return k
        oc = schema.OperatorCodeT()
        oc.builtinCode = builtin
        oc.deprecatedBuiltinCode = min(builtin, 127)
        oc.version = 1
        if custom is not None:
            oc.customCode = custom.encode()
        m.operatorCodes.append(oc)
        return len(m.operatorCodes) - 1

    floats = []
    for t in heads:
        f = tensor(sg.tensors[t].name.decode() + "_float", sg.tensors[t].shape, schema.TensorType.FLOAT32)
        op = schema.OperatorT()
        op.opcodeIndex, op.inputs, op.outputs = opcode(schema.BuiltinOperator.DEQUANTIZE), [t], [f]
        sg.operators.append(op)
        floats.append(f)
    a = tensor("anchors", (n, 4), schema.TensorType.FLOAT32, np.asarray(anchors, np.float32).tobytes())
    outs = [tensor("detection_boxes", (1, max_det, 4), schema.TensorType.FLOAT32),
            tensor("detection_classes", (1, max_det), schema.TensorType.FLOAT32),
            tensor("detection_scores", (1, max_det), schema.TensorType.FLOAT32),
            tensor("num_detections", (1,), schema.TensorType.FLOAT32)]
    fbb = flexbuffers.Builder()
    with fbb.Map():
        for k, v in options.items():
            if isinstance(v, bool):
                fbb.Bool(k, v)
            elif isinstance(v, int):
                fbb.Int(k, v)
            else:
                fbb.Float(k, v)
    op = schema.OperatorT()
    op.opcodeIndex = opcode(schema.BuiltinOperator.CUSTOM, "TFLite_Detection_PostProcess")
    op.inputs, op.outputs = floats + [a], outs
    op.customOptions = list(fbb.Finish())
    op.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
    sg.operators.append(op)
    sg.outputs = outs
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def detection_options(classes, max_det=10, regular=False, per_class=100, score=0.3, iou=0.5,
                      max_classes=1, scales=(10.0, 10.0, 5.0, 5.0)):
    return dict(max_detections=max_det, max_classes_per_detection=max_classes, detections_per_class=per_class,
                use_regular_nms=regular, nms_score_threshold=float(score), nms_iou_threshold=float(iou),
                num_classes=classes, y_scale=scales[0], x_scale=scales[1], h_scale=scales[2], w_scale=scales[3])


def tflm_detections(blob, qs):
    it = tflm_runtime.Interpreter.from_bytes(blob, arena_size=1 << 22)
    shape = fb.read_tflite(blob).tensors[fb.read_tflite(blob).inputs[0]].shape
    rows = []
    for q in qs:
        it.set_input(q.reshape(shape).astype(np.int8), 0)
        it.invoke()
        k = int(np.array(it.get_output(3)).reshape(-1)[0])
        boxes = np.array(it.get_output(0), np.float32).reshape(-1, 4)[:k].view(np.uint32)
        classes = np.array(it.get_output(1)).reshape(-1)[:k].astype(np.int64)
        scores = np.array(it.get_output(2), np.float32).reshape(-1)[:k].view(np.uint32)
        row = [k]
        for j in range(k):
            row += [int(v) for v in boxes[j]] + [int(classes[j]), int(scores[j])]
        rows.append(row)
    return rows


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
@unittest.skipIf(GXX is None, "needs g++")
class Detection(unittest.TestCase):
    """A two-head detector ending in TFLite_Detection_PostProcess: the
    generated model's detections equal TFLite Micro's, bit for bit."""

    def run_model(self, model, sizes, per_cell, seed, n=24, **options):
        anchors = grid_anchors(sizes, per_cell)
        blob = graft_detection(convert(model, seed=seed), anchors, **options)
        qs = random_inputs(blob, n, seed)
        want = tflm_detections(blob, qs)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "det.tflite")
            with open(path, "wb") as f:
                f.write(blob)
            tag = f"det{seed}"
            weights, header = os.path.join(d, f"{tag}_weights.hpp"), os.path.join(d, f"{tag}_model.hpp")
            layers, gen = tt.import_tflite_model_with_code(path, weights, header, tag)
            src = os.path.join(d, f"{tag}_driver.cpp")
            with open(src, "w") as f:
                f.write(DETECTION_DRIVER.replace("@HEADER@", os.path.basename(header)).replace("@NS@", tag))
            exe = os.path.join(d, f"{tag}_driver")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=0",
                            "-DTINYMIND_ENABLE_STD=0", "-I" + os.path.join(REPO, "cpp"),
                            "-I" + os.path.join(REPO, "cpp", "include"), "-I" + os.path.join(REPO, "include"),
                            "-I" + d, src, "-o", exe], check=True)
            stdin = "".join(" ".join(str(int(v)) for v in q.reshape(-1)) + "\n" for q in qs)
            out = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True).stdout
        got = [[int(v) for v in row.split()] for row in out.strip().split("\n")]
        self.assertEqual(len(got), len(want))
        for k, (g, w) in enumerate(zip(got, want)):
            self.assertEqual(g, w, f"input {k}")
        counts = [w[0] for w in want]
        self.assertGreater(min(max(counts), 1), 0, "no detections; the comparison is empty")
        self.assertLess(min(counts), options["max_detections"], "every input fills the output; the score "
                        "threshold and suppression decide nothing")
        return layers, gen, counts

    def test_fast_nms_one_map(self):
        model, sizes = ssd_like(maps=1, classes=3, background=True)
        layers, gen, counts = self.run_model(model, sizes, 2, 41, **detection_options(3, max_det=100, score=0.8,
                                                                                      iou=0.3))
        self.assertEqual(layers[-1].op_type, "DetectionPostProcess")
        self.assertEqual(layers[-1].geometry["NumBoxes"], 288)
        print(f"\n  fast NMS, 288 anchors: detections per input {counts}; arena {gen.plan.arena_size} bytes")

    def test_regular_nms_two_maps(self):
        """Two feature maps joined along the anchor axis (CONCATENATION along
        axis 1), no background column, regular NMS with a per-class limit."""
        model, sizes = ssd_like(maps=2, classes=2, background=False)
        layers, gen, counts = self.run_model(model, sizes, 2, 42, **detection_options(
            2, max_det=100, regular=True, per_class=40, score=0.8, iou=0.3, scales=(8.0, 10.0, 4.0, 5.0)))
        self.assertIn("Concat", [l.op_type for l in layers])
        self.assertEqual(layers[-1].geometry["NumBoxes"], 360)
        print(f"\n  regular NMS, 360 anchors: detections per input {counts}; arena {gen.plan.arena_size} bytes")

    def test_refusals(self):
        model, sizes = ssd_like(maps=1, classes=3, background=True)
        base = convert(model, seed=43)
        anchors = grid_anchors(sizes, 2)
        cases = [(dict(max_classes=2), "max_classes_per_detection 2 is not supported"),
                 (dict(iou=0.0), "nms_iou_threshold 0.0 is outside")]
        for kw, pattern in cases:
            with self.assertRaisesRegex(ValueError, pattern):
                tt.parse_tflite_model(graft_detection(base, anchors, **detection_options(3, **kw)))
        flat = anchors.copy()
        flat[5, 2] = 0.0                              # a zero-height anchor: an empty box, which TFLM rejects
        with self.assertRaisesRegex(ValueError, "anchor 5 can decode to an empty"):
            tt.parse_tflite_model(graft_detection(base, flat, **detection_options(3)))
        for field in range(4):
            for value in (np.nan, np.inf, -np.inf):   # a NaN center once passed (issue #466)
                broken = anchors.copy()
                broken[7, field] = value
                with self.assertRaisesRegex(ValueError, "anchor 7 can decode to an empty"):
                    tt.parse_tflite_model(graft_detection(base, broken, **detection_options(3)))
        # A negative h_scale puts the narrowest box at encoding 127; a scale
        # of 0, or one that takes exp past a double, gives no finite box.
        for scales in ((10.0, 10.0, -0.2, 5.0), (10.0, 10.0, 1e-5, 5.0), (10.0, 10.0, 5.0, 0.0), (0.0, 10.0, 5.0, 5.0)):
            with self.assertRaisesRegex(ValueError, "anchor 0 can decode to an empty"):
                tt.parse_tflite_model(graft_detection(base, anchors, **detection_options(3, scales=scales)))


TRAIN_CLI_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include "model.hpp"

int main()
{
    namespace m = digits;
    static int8_t input[m::kModelInputSize];
    static int8_t output[m::kModelOutputSize];
    alignas(m::kModelArenaAlignment) static int8_t arena[m::kModelArenaSize];
    static m::ModelTrainable params;
    static m::ModelTrainValue deltas[m::kModelDeltaSize];
    for (std::size_t i = 0; i < m::kModelInputSize; ++i)
    {
        input[i] = static_cast<int8_t>(static_cast<int>((i * 37u) % 256u) - 128);
    }
    m::initTrainable(params);
    m::forward(params, input, output, arena);
    const int before = output[3];
    for (int step = 0; step < 30; ++step)
    {
        m::forward(params, input, output, arena);
        m::crossEntropyDeltas(output, 3, deltas);
        m::backward(params, input, output, arena, deltas, 0.05f);
    }
    m::forward(params, input, output, arena);
    std::printf("%d %d\n", before, static_cast<int>(output[3]));
    return 0;
}
"""


@unittest.skipIf(GXX is None, "needs g++")
class Training(unittest.TestCase):
    """--train on the command line: the committed digits model with its last
    convolution's biases and two of its channels and the dense layer trained
    in float; 30 steps toward one class must raise that class's probability.
    (The exact comparison with PyTorch's autograd is in apps/import_onnx,
    which parses this same model.)"""

    def test_command_line(self):
        model = os.path.join(REPO, "examples", "tflite_digits_int8", "models", "digits_int8.tflite")
        layers = tt.parse_tflite_model(model)
        conv, dense = layers[-4].name, layers[-2].name
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(tt.main([model, "--namespace", "digits", "--out-dir", d,
                                      "--train", f"{conv}=0,2", "--train", f"{dense}=weights"]), 0)
            with open(os.path.join(d, "model.hpp")) as f:
                text = f.read()
            self.assertIn("inline void backward(", text)
            self.assertIn("typedef float ModelTrainValue;", text)
            self.assertIn('#include "qdense.hpp"\n', text)
            src = os.path.join(d, "train.cpp")
            with open(src, "w") as f:
                f.write(TRAIN_CLI_DRIVER)
            exe = os.path.join(d, "train")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG, "-DTINYMIND_ENABLE_FLOAT=1",
                            "-I", d, "-I", os.path.join(REPO, "cpp"), "-I", os.path.join(REPO, "cpp", "include"),
                            src, "-o", exe], check=True)
            before, after = (int(v) for v in subprocess.run([exe], capture_output=True, text=True,
                                                             check=True).stdout.split())
            print(f"\n  --train on digits_int8.tflite: class 3 output {before} -> {after} after 30 float steps")
            self.assertGreater(after, before + 50)
            self.assertEqual(tt.main([model, "--namespace", "digits", "--out-dir", d, "--train", f"{conv}=0,2",
                                      "--train-value-type", "q12.20", "--include-dir", "tinymind"]), 0)
            with open(os.path.join(d, "model.hpp")) as f:
                text = f.read()
            self.assertIn("tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy> ModelTrainValue", text)
            self.assertIn("#include <tinymind/qdense.hpp>\n", text)
            self.assertNotIn('#include "q', text)
            with self.assertRaisesRegex(ValueError, "qI.F"):
                tt.main([model, "--namespace", "digits", "--out-dir", d, "--train", f"{conv}=bias",
                         "--train-value-type", "half"])
            with self.assertRaisesRegex(ValueError, "LAYER=WHAT"):
                tt.main([model, "--namespace", "digits", "--out-dir", d, "--train", conv])
            with self.assertRaisesRegex(ValueError, "list of channels"):
                tt.main([model, "--namespace", "digits", "--out-dir", d, "--train", f"{conv}=all"])


ADAPT_CLI_DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "model.hpp"

static int8_t input[digits::kModelInputSize];
static int8_t plain[digits::kModelOutputSize];
static int8_t adapted[digits::kModelOutputSize];
alignas(digits::kModelArenaAlignment) static int8_t arena[digits::kModelArenaSize];
static digits::ModelCalibration calib;
static digits::ModelAdaptationTargets targets;
static digits::ModelAdaptation adapt;

// Eight pseudo-random frames. Each is calibrated on alone, then adapted
// against itself with momentum 1, so a = 1 and no bias moves: the adapted
// outputs must equal forward()'s, as must calibrate()'s. Prints the number
// of frames for which all three agree.
int main()
{
    uint32_t state = 12345u;
    int agree = 0;
    for (int f = 0; f < 8; ++f)
    {
        for (std::size_t i = 0; i < digits::kModelInputSize; ++i)
        {
            state = state * 1664525u + 1013904223u;
            input[i] = static_cast<int8_t>(static_cast<int>(state >> 24) - 128);
        }
        digits::resetCalibration(calib);
        digits::calibrate(calib, input, adapted, arena);
        digits::forward(input, plain, arena);
        bool same = std::memcmp(adapted, plain, sizeof(plain)) == 0;
        digits::calibrationTargets(calib, targets);
        digits::initAdaptation(adapt, targets, 0u);
        digits::forwardAdapted(adapt, input, adapted, arena);
        same = same && std::memcmp(adapted, plain, sizeof(plain)) == 0;
        agree += same ? 1 : 0;
    }
    std::printf("%d\n", agree);
    return 0;
}
"""


@unittest.skipIf(GXX is None, "needs g++")
class Adaptation(unittest.TestCase):
    """--adapt on the command line: the committed digits model with its three
    convolutions and its depthwise layer adapted. calibrate() and an
    adaptation of a frame against its own statistics must both leave the
    outputs exactly as forward() computes them. (apps/import_onnx tests the
    adaptation itself on a drifting input.)"""

    def test_command_line(self):
        model = os.path.join(REPO, "examples", "tflite_digits_int8", "models", "digits_int8.tflite")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(tt.main([model, "--namespace", "digits", "--out-dir", d,
                                      "--adapt", "conv0,dwconv1", "--adapt", "conv2", "--adapt", "conv5",
                                      "--adapt-pixel-step", "2"]), 0)
            with open(os.path.join(d, "model.hpp")) as f:
                text = f.read()
            self.assertIn("inline void forwardAdapted(", text)
            self.assertIn("constexpr std::size_t kModelAdaptedLayers   = 4;", text)
            self.assertIn("constexpr std::size_t kModelAdaptPixelStep  = 2;", text)
            src = os.path.join(d, "adapt.cpp")
            with open(src, "w") as f:
                f.write(ADAPT_CLI_DRIVER)
            exe = os.path.join(d, "adapt")
            subprocess.run([GXX, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-DTINYMIND_ENABLE_QUANTIZATION=1", ROUNDING_FLAG,
                            "-I", d, "-I", os.path.join(REPO, "cpp"), "-I", os.path.join(REPO, "cpp", "include"),
                            src, "-o", exe], check=True)
            agree = int(subprocess.run([exe], capture_output=True, text=True, check=True).stdout)
            self.assertEqual(agree, 8)
            with self.assertRaisesRegex(ValueError, "only convolutions and depthwise convolutions adapt"):
                tt.main([model, "--namespace", "digits", "--out-dir", d, "--adapt", "fc7"])
            with self.assertRaisesRegex(ValueError, "excludes"):
                tt.main([model, "--namespace", "digits", "--out-dir", d, "--adapt", "conv0", "--streaming"])


def lut_modules():
    """TFLite Micro's compression tool (the pip package's Python modules)."""
    import importlib
    base = "tflite_micro.tensorflow.lite.micro."
    return (importlib.import_module(base + "compression.compress"),
            importlib.import_module(base + "compression.spec"),
            importlib.import_module(base + "compression.lut"),
            importlib.import_module(base + "tools.model_editor"))


WEIGHT_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED")


def builtin_opcodes(blob):
    """The model with every operator code's builtin_code set. An older
    converter (the MLPerf Tiny models') writes only deprecated_builtin_code,
    and TFLite Micro's compression tool then merges every operator code
    into one: the compressed model runs SOFTMAX in every layer."""
    import flatbuffers
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
    for code in m.operatorCodes:
        code.builtinCode = max(code.builtinCode, code.deprecatedBuiltinCode)
    b = flatbuffers.Builder(0)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def cluster_codes(a, k, axis):
    """At most k distinct int8 codes per slice along axis (every code when
    axis is None): each slice's codes snapped to k evenly spaced levels
    between its extremes."""
    a = a.astype(np.int32)
    moved = a.reshape(1, -1) if axis is None else np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1)
    out = np.empty_like(moved)
    for r, row in enumerate(moved):
        lo, hi = int(row.min()), int(row.max())
        if len(np.unique(row)) <= k or hi == lo:
            out[r] = row
            continue
        levels = np.round(np.linspace(lo, hi, k)).astype(np.int32)
        out[r] = levels[np.abs(row[:, None] - levels[None, :]).argmin(axis=1)]
    if axis is None:
        return out.reshape(a.shape).astype(np.int8)
    shape = (a.shape[axis],) + tuple(d for i, d in enumerate(a.shape) if i != axis)
    return np.moveaxis(out.reshape(shape), 0, axis).astype(np.int8)


def lut_compress(blob, bits, per_tensor=False, last_axis=False, biases=False):
    """Cluster every weight tensor's codes to at most 2^bits values per
    table, then compress the model with TFLite Micro's own tool (LUT
    method, DECODE operators). One table per channel along the weights'
    quantized dimension (one table for a tensor with one scale), or along
    the last axis with last_axis, or one per tensor; with biases, the int32 biases too (one table per channel when
    they have per-channel scales). Returns the compressed flatbuffer and its
    encoded index plus value-table bytes over the weight tensors."""
    compress, spec, _, me = lut_modules()
    ops = fb.read_tflite(blob).operators
    weights = sorted({op.inputs[1] for op in ops if op.op in WEIGHT_OPS})
    bias_ts = sorted({op.inputs[2] for op in ops if op.op in WEIGHT_OPS and len(op.inputs) > 2
                      and op.inputs[2] >= 0}) if biases else []
    m = me.read(blob)
    sg = m.subgraphs[0]
    specs = []
    for t in weights:
        tensor = sg.tensors[t]
        a = np.frombuffer(bytes(tensor.buffer.data), np.int8).reshape(tensor.shape)
        scales = tensor.quantization.scales
        one_scale = not isinstance(scales, list) or len(scales) == 1
        axis = None if per_tensor or (one_scale and not last_axis) else (
            a.ndim - 1 if last_axis else (tensor.quantization.axis or 0))
        tensor.buffer.data = cluster_codes(a, 1 << bits, axis).tobytes()
        mode = spec.PerTensor() if axis is None else spec.PerChannel(axis)
        specs.append(spec.Tensor(0, t, [spec.LookUpTableCompression(bits, mode)]))
    for t in bias_ts:
        tensor = sg.tensors[t]
        per_channel = isinstance(tensor.quantization.scales, list) and len(tensor.quantization.scales) > 1
        n = 1 if per_channel else len(np.unique(np.frombuffer(bytes(tensor.buffer.data), np.int32)))
        specs.append(spec.Tensor(0, t, [spec.LookUpTableCompression(
            max(1, (n - 1).bit_length()), spec.PerChannel(0) if per_channel else spec.PerTensor())]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compressed = bytes(compress.compress(bytes(m.build()), specs))
    cm = fb.read_tflite(compressed)
    lut_bytes = 0
    for op in cm.operators:
        if op.op == "CUSTOM:" + tt.TFLM_DECODE:
            for k, out in enumerate(op.outputs):
                if cm.tensors[out].type == fb.INT8:
                    lut_bytes += cm.tensors[op.inputs[2 * k]].data.size
                    lut_bytes += cm.tensors[op.inputs[2 * k + 1]].data.size - tt.DECODE_DCM_BYTES
    return compressed, lut_bytes


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
class LutCompression(unittest.TestCase):
    """Models compressed by TFLite Micro's own tool (LUT method, TFLM_DECODE
    operators): decoded on the host, the weight layers palettized with the
    tool's index width, bit-exact with TFLM running the compressed model."""

    def run_lut(self, model, seed, bits, n=32, **kwargs):
        options = {k: kwargs.pop(k) for k in ("weights_blob", "lut_palettes") if k in kwargs}
        blob, lut_bytes = lut_compress(convert(model, seed=seed, per_tensor=kwargs.get("per_tensor", False)),
                                       bits, **kwargs)
        names = [o.op for o in fb.read_tflite(blob).operators]
        self.assertIn("CUSTOM:" + tt.TFLM_DECODE, names)
        qs = random_inputs(blob, n, seed)
        want = tflm_int8_outputs(blob, qs, False)
        with tempfile.TemporaryDirectory() as d:
            exe, layers, gen = build_model(blob, d, f"lut{seed}", **options)
            got = run_exe(exe, qs)
        mismatches = int((got != want).sum())
        self.assertEqual(mismatches, 0, f"{mismatches} of {want.size} outputs differ from TFLM")
        return layers, gen, lut_bytes

    def weight_layers(self, layers):
        return [i for i, l in enumerate(layers) if l.op_type in ("Conv", "DepthwiseConv", "Dense")]

    def test_per_channel_tables(self):
        # Conv, depthwise (tables along its last axis, the channels), a
        # pointwise conv and two FULLY_CONNECTED; the biases compressed too.
        layers, gen, lut_bytes = self.run_lut(residual_cnn(), 41, 4, biases=True)
        weighted = self.weight_layers(layers)
        self.assertEqual(sorted(gen.palette_layers), weighted)
        for i in weighted:
            self.assertEqual(layers[i].weight_lut_bits, 4)
            self.assertEqual((gen.palette_layers[i].bits, gen.palette_layers[i].per_channel), (4, True))
        # The generated weights take what TFLM's compressed tensors take:
        # the same index bits and the same value tables.
        self.assertEqual(gen.weight_bytes, lut_bytes)

    def test_per_tensor_tables(self):
        for model, seed, bits in ((separable_chain(), 42, 3), (mlp_tanh(), 43, 2), (residual_cnn(), 44, 7)):
            layers, gen, lut_bytes = self.run_lut(model, seed, bits, per_tensor=True)
            weighted = self.weight_layers(layers)
            self.assertEqual(sorted(gen.palette_layers), weighted)
            for i in weighted:
                self.assertEqual((gen.palette_layers[i].bits, gen.palette_layers[i].per_channel), (bits, False))
            self.assertEqual(gen.weight_bytes, lut_bytes)

    def test_layouts_tflm_reads_otherwise(self):
        # TFLite Micro's compressor also writes one table for a per-channel
        # tensor, or tables along the last axis of a CONV_2D's weights, but
        # its kernel ignores that and follows the quantization scales: TFLM
        # then runs other weights than were encoded. Both are refused.
        for kwargs, pattern in (({"per_tensor": True}, "compressed with one table, but TFLite Micro's kernel "
                                 "decodes it with a table per slice of axis 0"),
                                ({"last_axis": True}, "compressed with a table per slice of axis 3, but TFLite "
                                 "Micro's kernel decodes it with a table per slice of axis 0")):
            blob, _ = lut_compress(convert(residual_cnn(), seed=45), 3, **kwargs)
            with self.assertRaisesRegex(ValueError, pattern):
                tt.parse_tflite_model(blob)

    def test_options_without_palettes(self):
        # weights_blob, and lut_palettes=False, keep plain int8 weights (the
        # decoded codes), still TFLM's results.
        for options in ({"weights_blob": True}, {"lut_palettes": False}):
            layers, gen, _ = self.run_lut(residual_cnn(), 46, 4, **options)
            self.assertEqual(gen.palette_layers, {}, str(options))
            self.assertTrue(all(layers[i].weight_lut_bits == 4 for i in self.weight_layers(layers)))

    def test_decode_matches_the_tool(self):
        # decode_lut against TFLite Micro's own packing, for every index
        # width, per-tensor and per-channel tables along the first and last
        # axes, short tables (a stride below 2^bits), and int8 / int16 /
        # int32 values.
        _, _, lut, _ = lut_modules()
        rng = np.random.default_rng(7)
        cases = 0
        for bits in range(1, 8):
            for dtype, ftype in ((np.int8, fb.INT8), (np.int16, fb.INT16), (np.int32, fb.INT32)):
                for axis in (None, 0, 2):
                    shape = (3, 5, 4)
                    k = int(rng.integers(1, (1 << bits) + 1))
                    channels = 1 if axis is None else shape[axis]
                    info = np.iinfo(dtype)
                    tables = [np.sort(rng.choice(np.arange(max(info.min, -100000), min(info.max, 100000)),
                                                 size=k, replace=False)).astype(dtype) for _ in range(channels)]
                    idx = rng.integers(0, k, size=shape)
                    if axis is None:
                        values = tables[0][idx]
                    else:
                        ch = np.indices(shape)[axis]
                        values = np.stack([tables[c] for c in range(channels)])[ch, idx]
                    anc = lut.LutAncillaryData(bitwidth=bits, axis=lut.LutAncillaryData.PER_TENSOR_AXIS
                                               if axis is None else axis, value_table_stride=k,
                                               value_tables=lut.pack_lookup_tables(tables, k))
                    dcm = bytes([tt.DECODE_TYPE_LUT, 1, 0, 0]) + anc.to_user_data()
                    ancillary = np.frombuffer(dcm + anc.to_bytes(), np.uint8)
                    encoded = np.frombuffer(lut.pack_indices(idx, bits), np.uint8)
                    # The quantization TFLM's kernel follows: a scale per
                    # channel along the table axis (the first or the last).
                    out = fb.Tensor(index=0, name="w", shape=list(shape), type=ftype,
                                    scales=[1.0] * channels, quantized_dimension=0 if axis is None else axis)
                    got, got_bits, per_channel = tt.decode_lut(encoded, ancillary, out, "case")
                    self.assertEqual(got.dtype, np.dtype(dtype))
                    np.testing.assert_array_equal(got, values, err_msg=f"bits {bits} {dtype} axis {axis}")
                    self.assertEqual((got_bits, per_channel), (bits, axis is not None))
                    cases += 1
        self.assertEqual(cases, 63)

    def test_refusals(self):
        out = fb.Tensor(index=0, name="w", shape=[4], type=fb.INT8)
        enc = np.zeros(2, np.uint8)
        header = [0, 1, 0, 0, 1, (0xF << 4) | 4, 16] + [0] * 9
        for byte, value, pattern in ((0, 1, "Huffman decoding is not supported"),
                                     (0, 2, "pruning decoding is not supported"),
                                     (0, 200, "custom type 200 decoding is not supported"),
                                     (1, 2, "version"), (4, 2, "version"),
                                     (5, 0xF0, "bitwidth 0"), (6, 17, "stride of 17")):
            h = list(header)
            h[byte] = value
            with self.assertRaisesRegex(ValueError, pattern):
                tt.decode_lut(enc, np.array(h + [0] * 16, np.uint8), out, "case")
        with self.assertRaisesRegex(ValueError, "shorter than its 16-byte header"):
            tt.decode_lut(enc, np.zeros(8, np.uint8), out, "case")
        with self.assertRaisesRegex(ValueError, "fewer than the indices need"):
            tt.decode_lut(np.full(2, 0xFF, np.uint8), np.array(header + [0] * 4, np.uint8), out, "case")


@unittest.skipUnless(HAVE_STACK, "needs tensorflow and tflite-micro")
class Refusals(unittest.TestCase):
    """What the importer cannot run exactly is refused, never skipped."""

    def refuses(self, model, pattern, **kwargs):
        blob = convert(model, **kwargs)
        with self.assertRaisesRegex(ValueError, pattern):
            tt.parse_tflite_model(blob)


    def test_dynamic_sizes(self):
        """The converter writes a size that is not fixed as 1 and keeps -1 in
        the shape signature: only the batch may be free."""
        L = tf.keras.layers

        def model(height, width):
            x = L.Input((height, width, 3))
            y = L.Conv2D(4, 1)(x)           # 1x1: the shapes agree even for the 1 x 1 map
            return tf.keras.Model(x, L.Dense(5)(L.GlobalAveragePooling2D()(y)))

        def blob(height, width):
            c = tf.lite.TFLiteConverter.from_keras_model(model(height, width))
            c.optimizations = [tf.lite.Optimize.DEFAULT]
            rng = np.random.default_rng(4)
            c.representative_dataset = lambda: ([rng.standard_normal((1, height or 9, width or 7, 3)).astype(np.float32)]
                                                for _ in range(8))
            c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            c.inference_input_type = c.inference_output_type = tf.int8
            return c.convert()

        fixed = blob(9, 7)
        m = fb.read_tflite(fixed)
        self.assertEqual(m.tensors[m.inputs[0]].signature, [-1, 9, 7, 3])
        self.assertTrue(tt.parse_tflite_model(fixed))
        for height, width, axis in ((None, None, 1), (None, 7, 1), (9, None, 2)):
            with self.assertRaisesRegex(ValueError, f"axis {axis} has no fixed size"):
                tt.parse_tflite_model(blob(height, width))

    def test_sizes_known_only_at_run_time(self):
        """tf.reshape with the batch of tf.shape, and one that folds the map
        into the batch: the converter writes 1 for each size it does not
        know. Accepted, the layers after it read one position."""
        L = tf.keras.layers

        def model(kind, batch):
            def reshape(t):
                return tf.reshape(t, [tf.shape(t)[0], -1, 4] if kind == "tokens" else [-1, 4])
            x = L.Input((8, 8, 3), batch_size=batch)
            y = L.Lambda(reshape)(L.Conv2D(4, 3)(x))
            return tf.keras.Model(x, L.GlobalMaxPooling1D()(y) if kind == "tokens" else y)

        for kind, pattern in (("tokens", "is not fixed in the model"), ("batch", "reshapes 144 values")):
            with self.assertRaisesRegex(ValueError, pattern + "(.|\n)*fixed batch size"):
                tt.parse_tflite_model(convert(model(kind, None)))
            blob = convert(model(kind, 1), seed=33)
            qs = random_inputs(blob, 24, 33)
            with tempfile.TemporaryDirectory() as d:
                exe, _, _ = build_model(blob, d, kind)
                np.testing.assert_array_equal(run_exe(exe, qs), tflm_int8_outputs(blob, qs, False))

    def test_unsupported_op(self):
        L = tf.keras.layers
        x = L.Input((8,))
        y = L.Dense(8)(x)
        self.refuses(tf.keras.Model(x, L.Lambda(tf.abs)(y)), "unsupported operator ABS")

    def test_reduce_and_argmax_limits(self):
        L = tf.keras.layers
        x = L.Input((5, 4, 3))
        y = L.Conv2D(4, 3, padding="same")(x)
        self.refuses(tf.keras.Model(x, L.Lambda(lambda t: tf.reduce_max(t, axis=[1, 3]))(y)),
                     "only a contiguous run of axes")
        x = L.Input((8,))
        y = L.Dense(200)(x)
        self.refuses(tf.keras.Model(x, L.Lambda(lambda t: tf.argmax(t, axis=-1, output_type=tf.int32))(y)),
                     "indices up to 127")

    def test_resize_limits(self):
        L = tf.keras.layers
        # TFLite's bilinear kernel reads input row 1 of a 1-row input when it
        # resizes it to 62 rows.
        x = L.Input((1, 2, 3))
        y = L.Conv2D(4, 1)(x)
        y = L.Lambda(lambda t: tf.compat.v1.image.resize_bilinear(t, (62, 2)))(y)
        self.refuses(tf.keras.Model(x, L.Dense(3)(L.Flatten()(y))), "reads past the input")
        x = L.Input((4, 4, 3))
        y = L.Lambda(lambda t: tf.image.resize(t, (8, 8), method="nearest"))(L.Conv2D(4, 1)(x))
        self.refuses(tf.keras.Model(x, L.Dense(3)(L.Flatten()(y))),
                     "RESIZE_NEAREST_NEIGHBOR is not supported in a 16x8 model", sixteen=True)

    def test_layout_limits(self):
        L = tf.keras.layers
        # Five dimensions that stay five: none of size 1, and no two
        # neighbors kept together.
        x = L.Input((4, 6, 1))
        y = L.Lambda(lambda t: tf.transpose(tf.reshape(t, [2, 3, 2, 2, 5]), [4, 3, 2, 1, 0]))(L.Conv2D(5, 1)(x))
        y = L.Lambda(lambda t: tf.reshape(t, [1, 120]))(y)
        self.refuses(tf.keras.Model(x, L.Dense(3)(y)), "at most 4")
        # Batches [2, 2] against [1, 2]: the right operand has some of the
        # output's batch dimensions, not all of them or none.
        x = L.Input((4, 6, 1))
        a = L.Lambda(lambda t: tf.reshape(t, [2, 2, 4, 6]))(L.Conv2D(4, 1)(x))
        b = L.Lambda(lambda t: tf.reshape(t, [1, 2, 6, 8]))(L.Conv2D(4, 1)(x))
        m = L.Lambda(lambda v: tf.reshape(tf.matmul(v[0], v[1]), [1, 128]))([a, b])
        self.refuses(tf.keras.Model(x, L.Dense(3)(m)), "broadcasting batch dimensions")
        x = L.Input((4, 4, 3))
        y = L.Lambda(lambda t: tf.split(t, 2, axis=1))(L.Conv2D(4, 1)(x))
        self.refuses(tf.keras.Model(x, L.Dense(3)(L.Flatten()(y[0]))),
                     "SPLIT is not supported in a 16x8 model", sixteen=True)

    @unittest.skipUnless(HAVE_TF_KERAS, "needs tf_keras")
    def test_lstm_limits(self):
        K = tf_keras
        for cut, pattern in ((lambda t: t[:, 1:5, 2:6], "one at most"), (lambda t: t[:, ::2, :], "strides")):
            x = K.Input((8, 3), batch_size=1)
            y = K.layers.Lambda(cut)(K.layers.LSTM(8, return_sequences=True)(x))
            self.refuses(K.Model(x, K.layers.LSTM(4)(y)), pattern)
        x = K.Input((6, 3), batch_size=1)
        blob = convert(K.Model(x, K.layers.LSTM(4)(x)), seed=3)

        def relu(m, sg, op):
            op.builtinOptions.fusedActivationFunction = fb.ACT_RELU

        def scale(m, sg, op):
            sg.tensors[op.inputs[19]].quantization.scale = [0.0003]

        def peephole(m, sg, op):
            ins = [int(v) for v in op.inputs]
            ins[9] = ins[12]
            op.inputs = ins
        for change, pattern in ((relu, "only TANH"), (scale, "not a power of two"),
                                (peephole, "peephole connections")):
            with self.assertRaisesRegex(ValueError, pattern):
                tt.parse_tflite_model(edit_lstm(blob, change))

    def test_svdf_limits(self):
        good = [("svdf", {"state_bits": 8, "state_zp": -50})]
        cases = [(svdf_net([("svdf", {"bias": False})]), "TFLM refuses one without a bias"),
                 (svdf_net(good, batch=2), "a batch of one frame")]

        def per_channel(m, sg, op):
            sg.tensors[op.inputs[1]].quantization.scale = np.full(10, 0.004, np.float32)
            sg.tensors[op.inputs[1]].quantization.zeroPoint = np.zeros(10, np.int64)

        def odd_rank(m, sg, op):
            op.builtinOptions.rank = 3

        def mixed_state(m, sg, op):
            sg.tensors[op.inputs[4]].type = schema.TensorType.INT16

        def not_variable(m, sg, op):
            sg.tensors[op.inputs[4]].isVariable = False

        def hybrid(m, sg, op):
            op.builtinOptions.asymmetricQuantizeInputs = True
        for change, pattern in ((per_channel, "per tensor"), (odd_rank, "does not divide"),
                                (mixed_state, "keeps both in one type"), (not_variable, "not a variable tensor"),
                                (hybrid, "hybrid")):
            cases.append((edit_ops(svdf_net(good), schema.BuiltinOperator.SVDF, change), pattern))
        for blob, pattern in cases:
            with self.assertRaisesRegex(ValueError, pattern):
                tt.parse_tflite_model(blob)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.tflite")
            with open(path, "wb") as f:
                f.write(svdf_net(good))
            with self.assertRaisesRegex(ValueError, "keeps a state between calls"):
                tt.import_tflite_model_with_code(path, os.path.join(d, "w.hpp"), os.path.join(d, "m.hpp"), "s",
                                                 streaming=True)

    def test_sixteen_by_eight_sub(self):
        L = tf.keras.layers
        x = L.Input((8,))
        y = L.Subtract()([L.Dense(8)(x), L.Dense(8)(x)])
        self.refuses(tf.keras.Model(x, L.Dense(3)(y)), "SUB is not supported in a 16x8 model", sixteen=True)


if __name__ == "__main__":
    unittest.main()
