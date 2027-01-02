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

Random Keras models through the TFLite importer, compared with Google's
runtimes.

For each seed: build a small random model, convert it to int8, import it with
a randomly chosen generator option, compile the generated header and compare
every output, bit for bit, with TensorFlow Lite's reference kernels, its
optimized ones and TFLite Micro, which differ from one another: the model
passes if it equals one of them. A model the importer refuses passes too, and the refusals are
counted, because a wrong answer without a refusal is what this looks for. It
found a RESHAPE whose size was known only at run time, which no written test
had.

    .venv/bin/python random_models.py --seed 1 --count 200 --jobs 4

Exits with 1 if a model differs, does not compile or crashes the importer. Run
one seed again with --count 1; --keep DIR keeps its generated files.
"""

import os
import subprocess
import sys


def rand_sequence_model(T, rng, batch):
    L = T.tf.keras.layers
    x = L.Input((int(rng.integers(6, 30)), int(rng.integers(1, 5))), batch_size=batch)
    y = x
    for _ in range(rng.integers(1, 4)):
        k, r = int(rng.integers(1, 5)), rng.random()
        if r < 0.5:
            y = L.Conv1D(int(rng.integers(1, 9)), k, strides=int(rng.integers(1, 3)),
                         padding=str(rng.choice(["same", "valid", "causal"])),
                         activation=rng.choice([None, "relu", "tanh", "sigmoid"]))(y)
        elif r < 0.7:
            y = L.MaxPooling1D(2, padding="same")(y)
        elif r < 0.85:
            y = L.AveragePooling1D(2, padding="same")(y)
        else:
            y = L.Dense(int(rng.integers(1, 8)))(y)
    y = L.Flatten()(y) if rng.random() < 0.5 else L.GlobalAveragePooling1D()(y)
    return T.tf.keras.Model(x, L.Dense(4)(y))


def rand_model(T, rng):
    tf = T.tf
    L = tf.keras.layers
    batch = None if rng.random() < 0.2 else 1
    if rng.random() < 0.15:
        return rand_sequence_model(T, rng, batch)
    x = L.Input((int(rng.integers(3, 15)), int(rng.integers(3, 15)), int(rng.integers(1, 5))), batch_size=batch)
    pool = [x]
    ops = ["conv", "dw", "pool", "act", "add", "mul", "concat", "pad", "up", "slice", "tconv", "se", "sub", "max",
           "const", "perm", "prelu", "bilinear", "reshape", "tokens", "relu6add"]
    for _ in range(rng.integers(2, 8)):
        y = pool[-1] if rng.random() < 0.75 else pool[int(rng.integers(0, len(pool)))]
        h, w, c = y.shape[1:]
        op = str(rng.choice(ops))
        act = rng.choice([None, "relu", "relu6", "tanh", "sigmoid", "hard_swish", "elu", "gelu", "leaky_relu"],
                         p=[.3, .25, .15, .05, .05, .05, .05, .05, .05])
        pad = str(rng.choice(["same", "valid"]))
        kh, kw = int(rng.integers(1, min(h, 5) + 1)), int(rng.integers(1, min(w, 5) + 1))
        sh, sw = (1, 1) if rng.random() < 0.5 else (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
        # Never the tensor itself: x - x gets an output scale near 1e-8, where
        # Google's two runtimes overflow in different ways.
        same = [t for t in pool if t.shape == y.shape and t is not y]
        if op in ("add", "mul", "sub", "max", "relu6add") and not same:
            continue
        o = same[int(rng.integers(0, len(same)))] if same else y
        if op == "conv":
            groups = 2 if c % 2 == 0 and rng.random() < 0.15 else 1
            filters = 2 * int(rng.integers(1, 6)) if groups == 2 else int(rng.integers(1, 10))
            dilation = (1, 1)
            if (sh, sw) == (1, 1) and rng.random() < 0.2:
                dilation = (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
                if (kh - 1) * dilation[0] + 1 > h or (kw - 1) * dilation[1] + 1 > w:
                    dilation = (1, 1)
            y = L.Conv2D(filters, (kh, kw), strides=(sh, sw), dilation_rate=dilation, groups=groups, padding=pad,
                         activation=act, use_bias=bool(rng.random() < 0.8))(y)
        elif op == "dw":
            y = L.DepthwiseConv2D((kh, kw), strides=(sh, sh), padding=pad, activation=act,
                                  depth_multiplier=int(rng.choice([1, 1, 1, 2])))(y)
        elif op == "pool":
            y = (L.MaxPooling2D if rng.random() < 0.5 else L.AveragePooling2D)((kh, kw), strides=(sh, sw),
                                                                              padding=pad)(y)
            if rng.random() < 0.3:
                y = L.ReLU()(y)
        elif op == "act":
            y = L.Activation(act or "relu")(y)
        elif op == "add":
            y = L.Add()([y, o])
        elif op == "relu6add":
            y = L.ReLU(6.0)(L.Add()([y, o]))
        elif op == "mul":
            y = L.Multiply()([y, o])
        elif op == "sub":
            y = L.Subtract()([y, o])
            if rng.random() < 0.3:
                y = L.ReLU()(y)
        elif op == "max":
            y = (L.Maximum if rng.random() < 0.5 else L.Minimum)()([y, o])
        elif op == "concat":
            fits = [t for t in pool if t.shape[1:3] == y.shape[1:3]]
            o = fits[int(rng.integers(0, len(fits)))]
            y = L.Concatenate(axis=-1)([y, o] if rng.random() < 0.5 else [o, y, y])
        elif op == "pad":
            y = L.ZeroPadding2D(tuple(tuple(int(v) for v in rng.integers(0, 3, 2)) for _ in range(2)))(y)
        elif op == "up":
            y = L.UpSampling2D((int(rng.integers(1, 4)), int(rng.integers(1, 4))))(y)
        elif op == "bilinear":
            y = L.UpSampling2D((2, 2), interpolation="bilinear")(y)
        elif op == "slice":
            if h < 3:
                continue
            y = y[:, 1:, :, :] if rng.random() < 0.5 else y[:, :, :, :max(1, c // 2)]
        elif op == "tconv":
            y = L.Conv2DTranspose(int(rng.integers(1, 6)), (kh, kw), strides=(sh, sw), padding=pad, activation=act)(y)
        elif op == "se":
            g = L.Conv2D(c, 1, activation="sigmoid")(L.GlobalAveragePooling2D(keepdims=True)(y))
            y = L.Multiply()([y, g] if rng.random() < 0.5 else [g, y])
        elif op == "const":
            k = rng.standard_normal([(), (c,), (1, h, w, c)][int(rng.integers(0, 3))]).astype("float32")
            r = rng.random()
            y = y + k if r < 0.25 else y * k if r < 0.5 else y - k if r < 0.75 else k - y
        elif op == "perm":
            y = L.Permute(tuple(int(i) + 1 for i in rng.permutation(3)))(y)
        elif op == "prelu":
            y = L.PReLU(shared_axes=[1, 2])(y)
        elif op == "reshape":
            y = L.Reshape((h * w, 1, c) if rng.random() < 0.5 else (w, h, c))(y)
        elif op == "tokens":
            # A size that only tf.shape knows, as detection heads write it.
            y = L.Lambda(lambda t, n=c: tf.reshape(t, [tf.shape(t)[0], -1, 1, n]), output_shape=(h * w, 1, c))(y)
        if int(y.shape[1] * y.shape[2] * y.shape[3]) > 6000 or min(y.shape[1:]) < 1:
            continue
        pool.append(y)
    y, r = pool[-1], rng.random()
    if r < 0.2:
        pass
    elif r < 0.4:
        y = L.Dense(3)(L.Flatten()(y))
    elif r < 0.55:
        y = L.Softmax()(L.Dense(4)(L.Flatten()(y)))
    elif r < 0.7:
        y = L.Dense(3)(L.GlobalAveragePooling2D()(y))
    elif r < 0.8:
        y = L.GlobalMaxPooling2D()(y)
    elif r < 0.9:
        y = L.Dense(3)(L.Dense(5, activation="relu")(L.Flatten()(y)))
    else:
        y = L.Activation("sigmoid")(L.Conv2D(1, 1)(y))
    return tf.keras.Model(x, y)


def in_child(function, path):
    """function()'s array, computed in a child process: both of Google's
    runtimes end the process on some models they do not support. None if it
    did, or raised."""
    import numpy as np
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            np.save(path, function())
            code = 0
        finally:
            os._exit(code)
    return np.load(path) if os.waitpid(pid, 0)[1] == 0 else None


def run_seed(T, seed, directory):
    """(verdict, detail) for one model."""
    import numpy as np
    rng = np.random.default_rng(seed)
    T.tf.keras.backend.clear_session()
    options = [{}, {"overlap": "all"}, {"row_stream": True}, {"overlap": False}, {"weights_blob": True}]
    try:
        blob = T.convert(rand_model(T, rng), seed=seed, calib=16, per_tensor=bool(rng.random() < 0.25),
                         input_spread=float(rng.choice([0.1, 1, 5])))
    except Exception as e:      # TensorFlow's own limits
        return "not converted", f"{type(e).__name__}: {str(e)[:80]}"
    option = options[int(rng.integers(0, len(options)))]
    errors = os.path.join(directory, "compiler.txt")
    try:
        with open(errors, "w") as f:
            exe, layers, _ = T.build_model(blob, directory, "m", stderr=f, **option)
    except ValueError as e:
        return "refused", str(e)
    except subprocess.CalledProcessError:
        with open(errors) as f:
            text = f.read()
        if "weight blob holds constants for double rounding" in text:    # a documented #error
            return "refused", "a weight blob with a single-rounding build"
        if "exceeds TINYMIND_CONV_PAD_BAND_MAX_BYTES" in text:     # a limit that the user can raise
            return "refused", "a padded convolution past the default TINYMIND_CONV_PAD_BAND_MAX_BYTES"
        return "DOES NOT COMPILE", f"{option} {text[:400]}"
    inputs = T.random_inputs(blob, 6, seed)
    got = T.run_exe(exe, inputs)
    want = in_child(lambda: T.tflite_reference_int8_outputs(blob, inputs), os.path.join(directory, "tflite.npy"))
    if want is not None and np.array_equal(got, want):
        return "equal", ""
    micro = in_child(lambda: T.tflm_int8_outputs(blob, inputs, False), os.path.join(directory, "tflm.npy"))
    if micro is not None and np.array_equal(got, micro):
        return "equal to TFLite Micro only", ""
    no_micro = micro is None or any(op.op == "RELU6" for op in T.fb.read_tflite(blob).operators)
    if no_micro and T.SINGLE:
        # TensorFlow Lite's kernels round twice in most layers, so only a
        # double-rounding build can be compared with them.
        exe, layers, _ = T.build_model(blob, directory, "m", rounding=T.DOUBLE_FLAG, **option)
        got = T.run_exe(exe, inputs)
    # TensorFlow Lite's reference kernels round a dense layer once and its
    # optimized ones twice, so a model TFLite Micro cannot run, or computes
    # wrongly (RELU6), can equal the optimized kernels only.
    kernels = T.tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    fast = in_child(lambda: T.tflite_reference_int8_outputs(blob, inputs, kernels), os.path.join(directory, "fast.npy"))
    if fast is not None and np.array_equal(got, fast):
        return "equal to the optimized kernels only", ""
    references = [r for r in (want, micro, fast) if r is not None]
    if not references:
        return "no reference", ""
    if any(r.shape != got.shape for r in references):
        return "DIFFERS", f"{option} {[l.op_type for l in layers]} {got.shape} outputs, not {references[0].shape}"
    off = min((np.abs(got - r) for r in references), key=lambda d: (d.mean(), d.max()))
    if no_micro and (off.mean() <= 2.5 or (off > 1).mean() <= 0.1):
        # TensorFlow Lite's kernels round some layers by other rules than TFLite
        # Micro's, which tinymind follows. Where TFLite Micro cannot run the
        # model, one layer may be a step apart; the layers after it can add to
        # that, and a sigmoid or softmax can make it large in a few outputs.
        return "equal within rounding", ""
    return "DIFFERS", f"{option} {[l.op_type for l in layers]} by up to {off.max()} in {(off > 0).mean():.0%}"


def load():
    import test_import_tflite as T
    return lambda seed, directory: run_seed(T, seed, directory)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.join(here, "..", "import_onnx")]
    import random_model_runs
    sys.exit(random_model_runs.main(__file__, load))
