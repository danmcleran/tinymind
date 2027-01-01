#!/usr/bin/env python3
# Copyright (c) 2027 Dan McLeran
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

"""Train a small network that sorts heartbeats into three classes, convert it
to an int8 TensorFlow Lite model, and generate the tinymind model the C++
example runs.

    make cross-validate DATA=<recordings> PY=<python with numpy, tensorflow, tflite-micro>
    make regenerate DATA=<recordings> PY=<the same>

DATA is the directory fetch_data.py downloaded into (see ecg_data.py for the
beats and the people). The network and its training were chosen by
cross-validation over the 21 training recordings alone: seven folds of three
people. The 22 test recordings were run once, after that choice. The
committed model is the one of seed 1, whatever the others score.

Two parts feed the three outputs. Five numbers that say how early the beat is
decide between N and S. The shape of the beat, and how it differs from the
person's usual beat, can only raise or lower V: without that limit the network
learns what the few training people look like and finds fewer early beats.

Writes, next to this script:
  cross_validation.csv    per network, seed and fold: how each class was named
  test_results.csv        per test recording: the same, for every seed
  models/ecg_int8.tflite  the int8 model TFLiteConverter writes
  ecg_weights.hpp, ecg_model.hpp    tinymind's model
  reference.hpp           20 test beats of each class and TFLM's outputs
  test_set.bin            every test beat with TFLM's outputs (not committed)
"""

import argparse
import csv
import fcntl
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from tflite_micro.python.tflite_micro import runtime as tflm_runtime  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "apps", "import_tflite"))
import ecg_data  # noqa: E402
import tinymind_import_tflite as tt  # noqa: E402

keras = tf.keras
L = keras.layers

SEEDS = (1, 2, 3, 4, 5)
EPOCHS = 4
BATCH = 128
# Beats drawn for an epoch, N, S and V. There are 44,000, 800 and 4,000.
DRAWN = (12000, 4000, 4000)
RATE = 3e-3
DROPOUT = 0.4
CHANNELS = 8
SPACINGS = 5
SHIFT = 2                  # samples a training window is moved by at most
# The training draws S far more often than it occurs, so its output is
# lowered by this much afterwards. Chosen by cross-validation from 0, 1, 2, 3.
S_HANDICAP = 1.0
CALIBRATION = 1024
REFERENCE_BEATS = 20       # of each class
DATASET = "MIT-BIH Arrhythmia Database v1.0.0 (https://doi.org/10.13026/C2F305)"

# What a network sees: samples before and after the beat, which signals ("d"
# the beat less the usual beat, "w" the beat itself), and whether it gets the
# five spacing values. "chosen" is the example's; the others show what each
# part adds.
NETWORKS = {
    "chosen": (40, 40, "dw", True),
    "no_usual_beat": (40, 40, "w", True),
    "spacing_only": (0, 0, "", True),
    "long_window_only": (168, 88, "w", False),
}

# The training people in folds of three, dealt out there and back, those with
# many S beats first, so that no fold holds several of them.
FOLDS = ((209, 101, 205), (220, 215, 203), (207, 116, 106), (118, 112, 109), (223, 108, 115), (124, 208, 119),
         (114, 230, 122))


@keras.utils.register_keras_serializable("ecg")
class ShapeMovesVOnly(keras.constraints.Constraint):
    """Zeroes the weights from the shape's features to the N and S outputs."""

    def __init__(self, features):
        self.features = features

    def __call__(self, w):
        mask = np.ones(w.shape, np.float32)
        mask[-self.features:, :ecg_data.V] = 0.0
        return w * mask

    def get_config(self):
        return {"features": self.features}


def network(kind):
    """One flat input: the signals' samples, interleaved, then the spacing."""
    before, after, signals, spaced = NETWORKS[kind]
    samples = (before + after) * len(signals)
    x = L.Input((samples + SPACINGS * spaced,))
    parts = []
    if spaced:
        h = L.Dense(8, activation="relu")(x[:, samples:] if samples else x)
        parts.append(L.Dense(16, activation="relu")(h))
    if samples:
        h = L.Reshape((before + after, 1, len(signals)))(x[:, :samples] if spaced else x)

        def norm(h):
            return L.ReLU()(L.BatchNormalization()(h))
        h = norm(L.Conv2D(CHANNELS, (7, 1), (2, 1), padding="same", use_bias=False)(h))
        for taps in (7, 5, 5):
            h = norm(L.DepthwiseConv2D((taps, 1), (2, 2), padding="same", use_bias=False)(h))
            h = norm(L.Conv2D(CHANNELS, 1, use_bias=False)(h))
        # A weight for every step that is left, where a mean would forget when
        # things happened.
        h = norm(L.DepthwiseConv2D((h.shape[1], 1), use_bias=False)(h))
        parts.append(L.Dropout(DROPOUT)(L.Reshape((CHANNELS,))(h)))
    limit = ShapeMovesVOnly(CHANNELS) if len(parts) == 2 else None
    h = L.Concatenate()(parts) if len(parts) == 2 else parts[0]
    return keras.Model(x, L.Dense(len(ecg_data.CLASSES), kernel_constraint=limit, name="classes")(h))


def inputs(kind, data, index, rng=None):
    """The network's input for the beats; with rng, varied for training."""
    before, after, signals, spaced = NETWORKS[kind]
    parts = []
    if signals:
        move = np.full((len(index), 1), SHIFT) if rng is None else rng.integers(0, 2 * SHIFT + 1, (len(index), 1))
        at = np.arange(before + after)[None] + move
        beat = np.take_along_axis(data["window"][index], at, 1)
        usual = np.take_along_axis(data["usual"][index], at, 1)
        for name in signals:
            v = beat - usual if name == "d" else beat
            if rng is not None:
                if not parts:
                    gain = rng.uniform(0.75, 1.3, (len(index), 1))
                v = v * gain + rng.normal(0.0, 0.01, v.shape)
            parts.append(v)
        parts = [np.stack(parts, 2).reshape(len(index), -1)]
    if spaced:
        v = data["spacing"][index]
        parts.append(v if rng is None else v + rng.normal(0.0, 0.03, v.shape))
    return np.clip(np.concatenate(parts, 1), -1.0, 1.0).astype(np.float32)


def load(path, records, kind):
    before, after = NETWORKS[kind][:2]
    return ecg_data.load(path, records, before + SHIFT, after + SHIFT)


def train(kind, data, index, seed):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    label = data["label"]
    of_class = [index[label[index] == c] for c in range(len(DRAWN))]
    steps = sum(DRAWN) // BATCH
    model = network(kind)
    model.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(RATE, steps * EPOCHS)),
                  keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    for _ in range(EPOCHS):
        drawn = np.concatenate([rng.choice(b, n, replace=n > len(b)) for b, n in zip(of_class, DRAWN)])
        rng.shuffle(drawn)
        drawn = drawn[:steps * BATCH]
        model.fit(inputs(kind, data, drawn, rng), label[drawn], batch_size=BATCH, shuffle=False, verbose=0)
    kernel, bias = model.get_layer("classes").get_weights()
    bias[ecg_data.S] -= S_HANDICAP
    model.get_layer("classes").set_weights([kernel, bias])
    return model


def counts(label, fusion, named):
    """How the beats were named: N, S and V as each class, then the fusion
    beats, which are also counted in V."""
    c = np.zeros((4, 3), int)
    np.add.at(c, (label, named), 1)
    np.add.at(c, (np.full(np.count_nonzero(fusion), 3), named[fusion]), 1)
    return c


COLUMNS = [f"{a}_as_{b}" for a in (*ecg_data.CLASSES, "fusion") for b in ecg_data.CLASSES]


def add_to_csv(name, keys, rows):
    """Replaces the rows with the same keys. Runs may write at the same time."""
    with open(os.path.join(HERE, name), "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        new = {tuple(str(v) for v in r[:len(keys)]): [str(v) for v in r] for r in rows}
        kept = {tuple(r[:len(keys)]): r for r in list(csv.reader(f))[1:]}
        f.truncate(0)
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*keys, *COLUMNS])
        w.writerows(v for _, v in sorted({**kept, **new}.items()))


def describe(c):
    def share(a, b):
        return f"{100 * a / max(b, 1):.1f}%"
    return ", ".join(f"{name}: found {share(c[k, k], c[k].sum())}, right {share(c[k, k], c[:3, k].sum())}"
                     for k, name in enumerate(ecg_data.CLASSES))


def cross_validate(path, kind, seed):
    data = load(path, ecg_data.TRAIN, kind)
    total = np.zeros((4, 3), int)
    rows = []
    for fold, people in enumerate(FOLDS):
        held_out = np.isin(data["record"], people)
        model = train(kind, data, np.flatnonzero(~held_out), seed)
        index = np.flatnonzero(held_out)
        named = model.predict(inputs(kind, data, index), batch_size=1024, verbose=0).argmax(1)
        c = counts(data["label"][index], data["fusion"][index], named)
        rows.append([kind, seed, fold, *c.reshape(-1)])
        total += c
    add_to_csv("cross_validation.csv", ["network", "seed", "fold"], rows)
    print(f"{kind}, seed {seed}, {model.count_params()} parameters: {describe(total)}", flush=True)


def to_int8(model, calibration):
    model = keras.Model(model.input, L.Softmax()(model.output))
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([v[None]] for v in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def tflm(blob, x):
    """(int8 inputs, TFLM's int8 outputs) for float inputs x."""
    interpreter = tflm_runtime.Interpreter.from_bytes(blob, arena_size=100000)
    grid = interpreter.get_input_details(0)["quantization_parameters"]
    ratio = x / np.float32(grid["scales"][0])
    q = np.trunc(ratio + np.copysign(np.float32(0.5), ratio)) + grid["zero_points"][0]
    q = np.clip(q, -128, 127).astype(np.int8)
    out = []
    for v in q:
        interpreter.set_input(v[None], 0)
        interpreter.invoke()
        out.append(np.array(interpreter.get_output(0)).reshape(-1))
    return q, np.array(out, np.int8)


def generate(data, q, out, blob):
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    path = os.path.join(HERE, "models", "ecg_int8.tflite")
    with open(path, "wb") as f:
        f.write(blob)
    layers, g = tt.import_tflite_model_with_code(path, os.path.join(HERE, "ecg_weights.hpp"),
                                                 os.path.join(HERE, "ecg_model.hpp"), "ecg")
    print(f"{[l.op_type for l in layers]}, input {g.input_size} B, arena {g.plan.arena_size} B, "
          f"weights {g.weight_bytes} B, .tflite {len(blob)} B")

    # Not chosen for their results: evenly spaced among the test beats of each
    # class, in the order of the recordings. The order N, S, V repeats, so the
    # first beats are a smaller mixed set for a board with little memory.
    def spread(c):
        of_class = np.flatnonzero(data["label"] == c)
        return of_class[(np.arange(REFERENCE_BEATS) * len(of_class) + len(of_class) // 2) // REFERENCE_BEATS]
    pick = np.stack([spread(c) for c in range(len(ecg_data.CLASSES))], 1).reshape(-1)

    def arr(name, values, ctype, per_line):
        values = np.asarray(values).reshape(-1)
        rows = [", ".join(str(int(v)) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
        return f"    constexpr {ctype} {name}[{len(values)}] = {{\n        " + ",\n        ".join(rows) + "\n    };\n"

    before, after = NETWORKS["chosen"][:2]
    with open(os.path.join(HERE, "reference.hpp"), "w") as f:
        f.write("// Generated by examples/tflite_ecg_int8/train.py. Do not edit.\n//\n"
                f"// The beats below are extracted from the {DATASET}\n"
                "// and are made available under the Open Data Commons Attribution License v1.0\n"
                "// (https://opendatacommons.org/licenses/by/1-0/), like the database, and not under\n"
                "// this project's MIT license. See LICENSE-DATA.\n\n"
                "#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\nnamespace ecg_reference {\n"
                f"    constexpr std::size_t kSamples = {before + after};\n"
                f"    constexpr std::size_t kSpacings = {SPACINGS};\n"
                f"    constexpr std::size_t kInputs = {q.shape[1]};\n"
                f"    constexpr std::size_t kClasses = {len(ecg_data.CLASSES)};\n"
                f"    constexpr std::size_t kBeats = {len(pick)};\n"
                "    // Each beat: for every sample the beat less the usual beat, then the beat itself;\n"
                "    // after the samples, the five spacing values. The classes N, S and V take turns.\n"
                + arr("kInput", q[pick], "int8_t", 20)
                + "    // 0 N, 1 S, 2 V.\n" + arr("kLabel", data["label"][pick], "uint8_t", 15)
                + "    // The recording's number in the database.\n" + arr("kRecord", data["record"][pick], "uint8_t", 15)
                + "    // TFLM's int8 outputs.\n" + arr("kTflm", out[pick], "int8_t", 15)
                + "} // namespace ecg_reference\n")
    with open(os.path.join(HERE, "test_set.bin"), "wb") as f:
        for i in range(len(q)):
            f.write(q[i].tobytes() + bytes([int(data["label"][i])]) + out[i].tobytes())


def final(path):
    """Trains on all 21 people and runs the test recordings."""
    data = load(path, ecg_data.TRAIN, "chosen")
    test = load(path, ecg_data.TEST, "chosen")
    print(f"{len(data['label'])} training beats and {len(test['label'])} test beats; "
          f"{data['dropped']} and {test['dropped']} left out at the ends of the recordings")
    everything = np.arange(len(data["label"]))
    x = inputs("chosen", test, np.arange(len(test["label"])))

    def add(seed, kind, named):
        rows = []
        for record in ecg_data.TEST:
            m = test["record"] == record
            rows.append([seed, kind, record, *counts(test["label"][m], test["fusion"][m], named[m]).reshape(-1)])
        add_to_csv("test_results.csv", ["seed", "kind", "recording"], rows)
        print(f"seed {seed}, {kind}: {describe(counts(test['label'], test['fusion'], named))}", flush=True)
    for seed in SEEDS:
        model = train("chosen", data, everything, seed)
        add(seed, "float", model.predict(x, batch_size=1024, verbose=0).argmax(1))
        if seed == SEEDS[0]:
            order = np.random.default_rng(seed).permutation(len(everything))[:CALIBRATION]
            blob = to_int8(model, inputs("chosen", data, order))
            q, out = tflm(blob, x)
            add(seed, "int8", out.argmax(1))
            generate(test, q, out, blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", help="the directory fetch_data.py downloaded into")
    parser.add_argument("--cross-validate", choices=NETWORKS, metavar="NETWORK",
                        help=f"cross-validate one of {', '.join(NETWORKS)} on the training people, and generate nothing")
    parser.add_argument("--seed", type=int, default=SEEDS[0], help="for --cross-validate")
    parser.add_argument("--threads", type=int, default=0, help="threads to use, to run several at once")
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(min(args.threads, 1))
    tf.config.experimental.enable_op_determinism()
    if args.cross_validate:
        cross_validate(args.data, args.cross_validate, args.seed)
    else:
        final(args.data)


if __name__ == "__main__":
    main()
