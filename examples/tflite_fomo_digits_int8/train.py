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

Trains a FOMO-style detector on scenes composed from the UCI optical
digits, converts it to an int8 .tflite model, and generates the tinymind
model the C++ example runs:

  models/fomo_digits_int8.tflite   the int8 model (TFLiteConverter)
  weights.hpp, model.hpp           apps/import_tflite, with fomo=10, so
                                   model.hpp also has ModelFomoDecoder
  reference.hpp                    the input table, and for every test scene
                                   a hash of TFLite Micro's int8 outputs and
                                   the detection counts the decoder gives on
                                   them

Each scene is 32 x 32 pixels with one to four digits (8 x 8 each, not
overlapping) and sparse clutter; the model's output is an 8 x 8 grid of
cells, 4 pixels square, each a softmax over the background and the ten
digits. A digit's target is the cell holding its middle pixel. Test scenes are
composed from the test digits with a 32-bit LCG that the C++ program
repeats, so it rebuilds the same scenes from optdigits.tes.

Needs apps/import_tflite's venv (tensorflow and tflite-micro):

    ../../apps/import_tflite/.venv/bin/python -I train.py
"""
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from tflite_micro.python.tflite_micro import runtime as tflm_runtime  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "optical_digits")
sys.path.insert(0, os.path.join(HERE, "..", "..", "apps", "import_tflite"))
import tinymind_import_tflite as tt  # noqa: E402

cg = tt.cg
NAMESPACE = "fomo_digits"
SEED = 1
SIDE, CELL, DIGIT = 32, 4, 8
GRID = SIDE // CELL
CLASSES = 11                 # background, then digits 0..9 as classes 1..10
TRAIN_SCENES, TEST_SCENES = 8000, 600
TRAIN_LCG_SEED, TEST_LCG_SEED = 12345, 2026
EPOCHS = 100
OBJECT_WEIGHT = 100.0        # loss weight of an object cell against a background cell
CALIBRATION_SCENES = 400
MAX_DETECTIONS = 10
THRESHOLD = 0                # int8 softmax score: probability 0.5


def load(name):
    raw = np.loadtxt(os.path.join(DATA, name), delimiter=",", dtype=np.int64)
    return raw[:, :64].reshape(-1, DIGIT, DIGIT), raw[:, 64]


class Lcg:
    """The scene generator's random numbers (repeated in the C++ program)."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next(self, n):
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.state >> 8) % n


def compose(pixels, labels, rng, count):
    """count scenes of pixel values 0..16, and each scene's digits as
    (class, top, left)."""
    scenes, truths = [], []
    for _ in range(count):
        canvas = np.zeros((SIDE, SIDE), np.int64)
        for _k in range(SIDE * SIDE // 64):
            y = rng.next(SIDE)
            x = rng.next(SIDE)
            canvas[y, x] = 1 + rng.next(4)
        placed = []
        for _d in range(1 + rng.next(4)):
            idx = rng.next(len(labels))
            for _try in range(20):
                y = rng.next(SIDE - DIGIT + 1)
                x = rng.next(SIDE - DIGIT + 1)
                if all(abs(y - py) > DIGIT or abs(x - px) > DIGIT for _, py, px in placed):
                    canvas[y:y + DIGIT, x:x + DIGIT] = np.maximum(canvas[y:y + DIGIT, x:x + DIGIT], pixels[idx])
                    placed.append((int(labels[idx]) + 1, y, x))
                    break
        scenes.append(canvas)
        truths.append(placed)
    return np.array(scenes), truths


def targets(truths):
    t = np.zeros((len(truths), GRID, GRID), np.int64)
    for i, placed in enumerate(truths):
        for cls, y, x in placed:
            # The digit's middle, y + 3.5 in pixel indices, decides the cell.
            t[i, (2 * y + DIGIT - 1) // (2 * CELL), (2 * x + DIGIT - 1) // (2 * CELL)] = cls
    return t


def fomo_net():
    """Stride 4: a stride-2 convolution, a 3x3 one, another at stride 2, a
    1x1 mixing layer and the 1x1 class layer, then the per-cell softmax."""
    L = tf.keras.layers
    x = L.Input((SIDE, SIDE, 1))
    h = L.Conv2D(16, 3, strides=2, padding="same", activation="relu")(x)
    h = L.Conv2D(32, 3, padding="same", activation="relu")(h)
    h = L.Conv2D(32, 3, strides=2, padding="same", activation="relu")(h)
    h = L.Conv2D(32, 1, activation="relu")(h)
    h = L.Conv2D(CLASSES, 1)(h)
    y = L.Softmax()(h)
    return tf.keras.Model(x, y)


def match(detections, placed):
    """(true positives, false positives, centroid errors in pixels): a
    detection is right when its class is a digit's and its centroid falls in
    that digit's 8 x 8 box, each digit matched once."""
    used = [False] * len(placed)
    tp = fp = 0
    errors = []
    for y, x, _cells, cls, _score in detections:
        cy, cx = y * CELL / 256.0, x * CELL / 256.0
        for j, (gc, gy, gx) in enumerate(placed):
            if not used[j] and gc == cls and gy <= cy < gy + DIGIT and gx <= cx < gx + DIGIT:
                used[j] = True
                tp += 1
                errors.append(float(np.hypot(cy - (gy + DIGIT / 2), cx - (gx + DIGIT / 2))))
                break
        else:
            fp += 1
    return tp, fp, errors


def fnv1a(values):
    h = 2166136261
    for v in values:
        h = ((h ^ (int(v) & 0xFF)) * 16777619) & 0xFFFFFFFF
    return h


def main():
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    train_px, train_y = load("optdigits.tra")
    test_px, test_y = load("optdigits.tes")
    x_train, truth_train = compose(train_px, train_y, Lcg(TRAIN_LCG_SEED), TRAIN_SCENES)
    x_test, truth_test = compose(test_px, test_y, Lcg(TEST_LCG_SEED), TEST_SCENES)
    y_train = targets(truth_train)
    weights = np.where(y_train > 0, OBJECT_WEIGHT, 1.0).astype(np.float32)

    model = fomo_net()
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy")
    model.fit((x_train / 16.0)[..., None].astype(np.float32), y_train, sample_weight=weights, batch_size=64,
              epochs=EPOCHS, verbose=0, shuffle=True)

    calib = (x_train[:CALIBRATION_SCENES] / 16.0)[..., None].astype(np.float32)

    def representative():
        for i in range(len(calib)):
            yield [calib[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    tflite_path = os.path.join(HERE, "models", "fomo_digits_int8.tflite")
    with open(tflite_path, "wb") as f:
        f.write(blob)

    layers, generated = tt.import_tflite_model_with_code(
        tflite_path, os.path.join(HERE, "weights.hpp"), os.path.join(HERE, "model.hpp"), NAMESPACE,
        fomo=MAX_DETECTIONS)
    print(f"{len(layers)} layers: {[l.op_type for l in layers]}")
    print(f"arena {generated.plan.arena_size} B (unshared {generated.plan.unshared_size} B), "
          f"weights {generated.weight_bytes} B")

    first = layers[0]
    table = [max(-128, min(127, tt.tflite_round(float(np.float32(p / 16.0) / np.float32(first.input_scale)))
                           + first.input_zp)) for p in range(17)]

    # TFLM's outputs for every test scene, and what the decoder makes of them.
    interp = tflm_runtime.Interpreter.from_bytes(blob)
    hashes, counts = [], []
    tp = fp = 0
    errors = []
    for scene, placed in zip(x_test, truth_test):
        interp.set_input(np.array([table[v] for v in scene.reshape(-1)], np.int8).reshape(1, SIDE, SIDE, 1), 0)
        interp.invoke()
        out = np.array(interp.get_output(0)).reshape(-1).astype(np.int64)
        hashes.append(fnv1a(out))
        found = cg.fomo_decode(out, GRID, GRID, CLASSES, THRESHOLD, 1, False, MAX_DETECTIONS)
        counts.append(len(found))
        t, f, e = match(found, placed)
        tp, fp = tp + t, fp + f
        errors += e
    total = sum(len(p) for p in truth_test)
    print(f"TFLM int8, threshold 0.5: {tp} of {total} digits found, {fp} false detections, "
          f"mean centroid error {np.mean(errors):.2f} px")

    def arr(name, values, ctype, per_line=12, fmt=str):
        rows = [", ".join(fmt(v) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
        return f"    constexpr {ctype} {name}[{len(values)}] = {{\n        " + ",\n        ".join(rows) + "\n    };\n"

    with open(os.path.join(HERE, "reference.hpp"), "w") as f:
        f.write(tt.ti.copyright_block("examples/tflite_fomo_digits_int8/train.py")
                + "\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\n"
                f"namespace {NAMESPACE} {{\n"
                "    // Pixel value 0..16 -> the model's int8 input grid.\n"
                + arr("kPixelToInput", table, "int8_t", 17)
                + f"    constexpr std::size_t kTestScenes = {TEST_SCENES};\n"
                + f"    constexpr uint32_t kTestLcgSeed = {TEST_LCG_SEED}u;\n"
                + f"    constexpr int8_t kThreshold = {THRESHOLD};\n"
                + "    // FNV-1a of TFLM's int8 outputs for each test scene.\n"
                + arr("kTflmOutputHash", hashes, "uint32_t", 6, lambda v: f"0x{v:08X}u")
                + "    // How many detections the decoder gives on TFLM's outputs, per scene.\n"
                + arr("kTflmDetections", counts, "uint8_t", 30)
                + f"    constexpr std::size_t kTflmTruePositives = {tp};\n"
                + f"    constexpr std::size_t kTflmFalsePositives = {fp};\n"
                + f"}} // namespace {NAMESPACE}\n")


if __name__ == "__main__":
    main()
