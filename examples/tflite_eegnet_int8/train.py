#!/usr/bin/env python3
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

"""Train EEGNet on motor imagery EEG, convert it to two int8 TensorFlow Lite
models that compute the same function in a different order, and generate the
tinymind models the C++ example runs.

    make regenerate DATA=<recordings> PY=<python with numpy, tensorflow, tflite-micro>
    make cross-validate DATA=<recordings> PY=<the same>

DATA is the directory fetch_data.py downloaded into (see eeg_data.py for the
trials). The network and its training follow the reduced EEGNet of Wang et al.
(https://arxiv.org/abs/2004.00077): 38 electrodes, 53.3 samples per second and
2 seconds per trial, tested on people it was not trained on. Five folds of 21
subjects are tested in turn; the committed model is the last fold's, trained
on 84 subjects.

EEGNet filters every electrode in time and then combines the electrodes.
spatial_first() rewrites the trained network to combine them first. Both
steps are linear, so the result is the same (to float rounding), but the
temporal filters then run on 16 signals and not on 8 copies of 38.

Writes, next to this script:
  cross_validation.csv    accuracy of every fold that was run
  models/*.tflite         the two int8 models TFLiteConverter writes
  published_*.hpp         tinymind's model with the published order
  swapped_*.hpp           tinymind's model with the electrodes combined first
  reference.hpp           20 test trials and TFLM's outputs for both models
  test_set.bin            every test trial with TFLM's outputs (not committed)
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
import eeg_data  # noqa: E402
import tinymind_import_tflite as tt  # noqa: E402

SEED = 1
EPOCHS = 100
BATCH = 16
FOLDS = 5
FOLD_SUBJECTS = 21
TEMPORAL_FILTERS = 8
SPATIAL_PER_TEMPORAL = 2
KERNEL = 43            # ceil(128 / 3) samples, 0.8 s
MICROVOLTS = 50.0      # the network's input is microvolts / 50 ...
LIMIT = 5.0            # ... cut to +-5, which is +-250 microvolts
CALIBRATION = 512
REFERENCE_SUBJECTS = 5
CSV = os.path.join(HERE, "cross_validation.csv")
DATASET = "EEG Motor Movement/Imagery Dataset v1.0.0 (https://doi.org/10.13026/C28G6P)"

keras = tf.keras
L = keras.layers


def scaled(x):
    return np.clip(x / MICROVOLTS, -LIMIT, LIMIT).astype(np.float32)


def eegnet():
    """The published order: [time, electrode, 1]."""
    x = L.Input((eeg_data.SAMPLES, len(eeg_data.ELECTRODES), 1))
    h = L.Conv2D(TEMPORAL_FILTERS, (KERNEL, 1), padding="same", use_bias=False, name="temporal")(x)
    h = L.BatchNormalization(name="temporal_bn")(h)
    h = L.DepthwiseConv2D((1, len(eeg_data.ELECTRODES)), depth_multiplier=SPATIAL_PER_TEMPORAL, use_bias=False,
                          depthwise_constraint=keras.constraints.MaxNorm(1.0, axis=[0, 1]), name="spatial")(h)
    h = L.BatchNormalization(name="spatial_bn")(h)
    h = L.Activation("elu")(h)
    h = L.Dropout(0.1)(L.AveragePooling2D((3, 1))(h))
    h = L.SeparableConv2D(16, (16, 1), padding="same", use_bias=False, name="separable")(h)
    h = L.BatchNormalization(name="separable_bn")(h)
    h = L.Activation("elu")(h)
    h = L.Dropout(0.1)(L.AveragePooling2D((8, 1))(h))
    h = L.Dense(len(eeg_data.CLASSES), kernel_constraint=keras.constraints.MaxNorm(0.25), name="dense")(L.Flatten()(h))
    return keras.Model(x, L.Softmax()(h))


def spatial_first(model):
    """The same function with the electrodes, now the input's channels,
    combined first: [time, 1, electrode]."""
    def norm(name):
        """A trained batch normalization as y = gain * x + offset."""
        layer = model.get_layer(name)
        gamma, beta, mean, variance = layer.get_weights()
        gain = gamma / np.sqrt(variance + layer.epsilon)
        return gain, beta - mean * gain

    copies = SPATIAL_PER_TEMPORAL
    taps = model.get_layer("temporal").get_weights()[0][:, 0, 0, :]                   # [time, filter]
    mix = model.get_layer("spatial").get_weights()[0][0].reshape(len(eeg_data.ELECTRODES), -1)  # [electrode, output]
    gain1, offset1 = norm("temporal_bn")
    gain2, offset2 = norm("spatial_bn")
    gain3, offset3 = norm("separable_bn")
    depthwise, pointwise = model.get_layer("separable").get_weights()

    x = L.Input((eeg_data.SAMPLES, 1, len(eeg_data.ELECTRODES)))
    h = L.Conv2D(TEMPORAL_FILTERS * copies, 1, use_bias=False, name="spatial")(x)
    h = L.DepthwiseConv2D((KERNEL, 1), padding="same", name="temporal")(h)
    h = L.AveragePooling2D((3, 1))(L.Activation("elu")(h))
    h = L.SeparableConv2D(16, (16, 1), padding="same", name="separable")(h)
    h = L.AveragePooling2D((8, 1))(L.Activation("elu")(h))
    h = L.Dense(len(eeg_data.CLASSES), name="dense")(L.Flatten()(h))
    out = keras.Model(x, L.Softmax()(h))
    out.get_layer("spatial").set_weights([mix[None, None]])
    out.get_layer("temporal").set_weights([(np.repeat(taps * gain1, copies, 1) * gain2)[:, None, :, None],
                                           mix.sum(0) * np.repeat(offset1, copies) * gain2 + offset2])
    out.get_layer("separable").set_weights([depthwise, pointwise * gain3, offset3])
    out.get_layer("dense").set_weights(model.get_layer("dense").get_weights())
    return out


def to_int8(model, calibration):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([v[None]] for v in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def tflm(blob, x):
    """(int8 inputs, TFLM's int8 outputs) for scaled float trials x."""
    interpreter = tflm_runtime.Interpreter.from_bytes(blob, arena_size=400000)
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


def run_fold(root, fold, epochs):
    """Trains on every subject but the fold's; returns everything about it."""
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    x, y, who = eeg_data.load(root, eeg_data.SUBJECTS)
    x = scaled(x)
    test_subjects = eeg_data.SUBJECTS[fold * FOLD_SUBJECTS:(fold + 1) * FOLD_SUBJECTS]
    test = np.isin(who, test_subjects)
    model = eegnet()
    model.compile(keras.optimizers.Adam(1e-2), "sparse_categorical_crossentropy")

    def rate(epoch):
        return 1e-2 if epoch < epochs // 5 else 1e-3 if epoch < epochs // 2 else 1e-4

    model.fit(x[~test][..., None], y[~test], batch_size=BATCH, epochs=epochs, verbose=0,
              callbacks=[keras.callbacks.LearningRateScheduler(rate)])
    swapped = spatial_first(model)
    order = np.random.default_rng(SEED).permutation(np.count_nonzero(~test))[:CALIBRATION]
    calibration = x[~test][order]
    r = {"x": x[test], "y": y[test], "who": who[test], "blobs": {}, "out": {}}
    p = model.predict(x[test][..., None], batch_size=256, verbose=0)
    r["float"] = p
    r["swap_error"] = float(np.abs(p - swapped.predict(x[test][:, :, None], batch_size=256, verbose=0)).max())
    for name, m, shape in (("published", model, (0, 1, 2, None)), ("swapped", swapped, (0, 1, None, 2))):
        def view(v, axis=shape.index(None)):
            return np.expand_dims(v, axis)
        r["blobs"][name] = to_int8(m, view(calibration))
        q, r["out"][name] = tflm(r["blobs"][name], view(x[test]))
        r.setdefault("q", q.reshape(len(q), -1))
        assert np.array_equal(r["q"], q.reshape(len(q), -1)), "the two models quantize their input differently"
    return r


def accuracy(scores, y):
    return float(np.mean(scores.argmax(1) == y))


def report(fold, r):
    confusion = np.zeros((4, 4), int)
    np.add.at(confusion, (r["y"], r["out"]["swapped"].argmax(1)), 1)
    row = [fold, len(r["y"]), *(f"{accuracy(s, r['y']):.4f}" for s in (r["float"], r["out"]["published"],
                                                                     r["out"]["swapped"])), *confusion.reshape(-1)]
    print(f"fold {fold}: float {row[2]}, int8 published order {row[3]}, int8 swapped {row[4]}; "
          f"swapping moves a float probability by at most {r['swap_error']:.1e}", flush=True)
    print(f"  confusion (rows: true class) {confusion.tolist()}")
    return row


def add_to_csv(row):
    """Replaces the fold's row. Folds may run at the same time."""
    names = [c.replace(" ", "_") for c in eeg_data.CLASSES]
    with open(CSV, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [old for old in list(csv.reader(f))[1:] if int(old[0]) != row[0]] + [row]
        f.truncate(0)
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["fold", "trials", "float", "int8_published", "int8_swapped",
                    *(f"{a}_as_{b}" for a in names for b in names)])
        w.writerows(sorted(rows, key=lambda r: int(r[0])))


def generate(r):
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    for name, blob in r["blobs"].items():
        path = os.path.join(HERE, "models", f"eegnet_{name}_int8.tflite")
        with open(path, "wb") as f:
            f.write(blob)
        layers, g = tt.import_tflite_model_with_code(path, os.path.join(HERE, f"{name}_weights.hpp"),
                                                     os.path.join(HERE, f"{name}_model.hpp"), f"eegnet_{name}")
        print(f"{name}: {[l.op_type for l in layers]}, input {g.input_size} B, arena {g.plan.arena_size} B, "
              f"weights {g.weight_bytes} B")

    # Not chosen for their results: the first trial of each class, for the
    # first five test subjects.
    pick = [int(np.flatnonzero((r["who"] == s) & (r["y"] == c))[0])
            for s in sorted(set(r["who"]))[:REFERENCE_SUBJECTS] for c in range(4)]

    def arr(name, values, ctype, per_line):
        values = np.asarray(values).reshape(-1)
        rows = [", ".join(str(int(v)) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
        return f"    constexpr {ctype} {name}[{len(values)}] = {{\n        " + ",\n        ".join(rows) + "\n    };\n"

    with open(os.path.join(HERE, "reference.hpp"), "w") as f:
        f.write("// Generated by examples/tflite_eegnet_int8/train.py. Do not edit.\n//\n"
                f"// The trials below are extracted from the {DATASET}\n"
                "// and are made available under the Open Data Commons Attribution License v1.0\n"
                "// (https://opendatacommons.org/licenses/by/1-0/), like the dataset, and not under\n"
                "// this project's MIT license. See LICENSE-DATA.\n\n"
                "#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\nnamespace eegnet {\n"
                f"    constexpr std::size_t kSamples = {eeg_data.SAMPLES};\n"
                f"    constexpr std::size_t kElectrodes = {len(eeg_data.ELECTRODES)};\n"
                f"    constexpr std::size_t kClasses = {len(eeg_data.CLASSES)};\n"
                f"    constexpr std::size_t kTrials = {len(pick)};\n"
                "    // The first trial of each class for five test subjects: samples of 38 int8\n"
                "    // electrode values, one sample after another.\n"
                + arr("kInput", r["q"][pick], "int8_t", len(eeg_data.ELECTRODES))
                + "    // 0 left fist, 1 right fist, 2 rest, 3 feet.\n" + arr("kLabel", r["y"][pick], "uint8_t", 4)
                + "    // The subject's number in the dataset.\n" + arr("kSubject", r["who"][pick], "uint8_t", 4)
                + "    // TFLM's int8 outputs for the published order and for the swapped one.\n"
                + arr("kTflmPublished", r["out"]["published"][pick], "int8_t", 4)
                + arr("kTflmSwapped", r["out"]["swapped"][pick], "int8_t", 4)
                + "} // namespace eegnet\n")
    with open(os.path.join(HERE, "test_set.bin"), "wb") as f:
        for i in range(len(r["y"])):
            f.write(r["q"][i].tobytes() + bytes([int(r["y"][i])]) + r["out"]["published"][i].tobytes()
                    + r["out"]["swapped"][i].tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", help="the directory fetch_data.py downloaded into")
    parser.add_argument("--fold", type=int, choices=range(FOLDS), help="test this fold and do not "
                        "generate the models")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="for a quick trial of this script")
    args = parser.parse_args()
    fold = FOLDS - 1 if args.fold is None else args.fold
    r = run_fold(args.data, fold, args.epochs)
    add_to_csv(report(fold, r))
    if args.fold is None:
        generate(r)


if __name__ == "__main__":
    main()
