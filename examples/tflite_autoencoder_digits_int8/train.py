"""Train an autoencoder on the optical digits 0 to 4, quantize it to int8, and
generate the tinymind model the C++ example runs:

  models/autoencoder_digits_int8.tflite   the int8 model (TFLiteConverter)
  weights.hpp, model.hpp   apps/import_tflite, with reconstruction=True, so
                           model.hpp also has modelReconstructionError()
  reference.hpp            the input table; for every test image a hash of
                           TFLite Micro's int8 outputs; and the float model's
                           AUROC for each kind of anomaly

Digits 0 to 4 are normal. The model sees four in five of optdigits.tra's; every
fifth one is held out to set the alarm threshold. The anomalies are the digits
5 to 9 and three kinds of damage to normal test digits, made by a 32-bit LCG
that the C++ program repeats.

Needs apps/import_tflite's venv (tensorflow and tflite-micro):

    ../../apps/import_tflite/.venv/bin/python -I train.py          regenerate
    ../../apps/import_tflite/.venv/bin/python -I train.py --study  float AUROCs
                                      over five seeds and both class splits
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
NAMESPACE = "autoencoder_digits"
SEED = 1
PIXELS, SIDE = 64, 8
HIDDEN, LATENT = 48, 8       # chosen on the training digits alone
EPOCHS = 150
HOLD_OUT = 5                 # every fifth normal training digit sets the threshold
KINDS = ("unseen digit", "lost columns", "inverted patch", "pixel noise")
DEFECT_SEEDS = (101, 102, 103)
NOISE = 6                    # the largest change of a noisy pixel, of 16


def load(name):
    raw = np.loadtxt(os.path.join(DATA, name), delimiter=",", dtype=np.int64)
    return raw[:, :PIXELS], raw[:, PIXELS]


class Lcg:
    """The damage's random numbers (repeated in the C++ program)."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next(self, n):
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.state >> 8) % n


def lost_columns(images, seed):
    """Two neighbouring columns of the sensor read 0."""
    rng, out = Lcg(seed), images.copy()
    for image in out:
        c = 1 + rng.next(5)
        image.reshape(SIDE, SIDE)[:, c:c + 2] = 0
    return out


def inverted_patch(images, seed):
    """A 3 x 3 patch is inverted."""
    rng, out = Lcg(seed), images.copy()
    for image in out:
        r = rng.next(6)
        c = rng.next(6)
        patch = image.reshape(SIDE, SIDE)[r:r + 3, c:c + 3]
        patch[:] = 16 - patch
    return out


def pixel_noise(images, seed):
    """Every pixel moves by up to NOISE, clipped to 0..16."""
    rng, out = Lcg(seed), images.copy()
    for image in out:
        for p in range(PIXELS):
            image[p] = min(16, max(0, int(image[p]) + rng.next(2 * NOISE + 1) - NOISE))
    return out


def test_sets(pixels, labels, normal):
    good = pixels[np.isin(labels, normal)]
    return [good, pixels[~np.isin(labels, normal)], lost_columns(good, DEFECT_SEEDS[0]),
            inverted_patch(good, DEFECT_SEEDS[1]), pixel_noise(good, DEFECT_SEEDS[2])]


def autoencoder():
    L = tf.keras.layers
    x = L.Input((PIXELS,))
    h = L.Dense(HIDDEN, activation="relu")(x)
    h = L.Dense(LATENT, activation="relu")(h)
    h = L.Dense(HIDDEN, activation="relu")(h)
    return tf.keras.Model(x, L.Dense(PIXELS, activation="sigmoid")(h))


def train(fit_px, seed):
    tf.keras.utils.set_random_seed(seed)
    model = autoencoder()
    x = (fit_px / 16.0).astype(np.float32)
    steps = EPOCHS * -(-len(x) // 64)
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(2e-3, steps)),
                  loss="mse")
    model.fit(x, x, batch_size=64, epochs=EPOCHS, verbose=0, shuffle=True)
    return model


def auroc(normal, anomalous):
    """The chance that an anomaly scores above a normal image, ties half."""
    s = np.concatenate([normal, anomalous])
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    n, m = len(normal), len(anomalous)
    return float((ranks[n:].sum() - m * (m + 1) / 2.0) / (n * m))


def float_scores(model, images):
    x = (images / 16.0).astype(np.float32)
    return ((model.predict(x, verbose=0) - x) ** 2).mean(axis=1)


def gaussian(fit_px, full, reg=0.0025):
    """The float Gaussian the C++ baselines quantize."""
    x = fit_px / 16.0
    mu = x.mean(axis=0)
    c = np.cov(x.T, bias=True)
    c = (c if full else np.diag(np.diag(c))) + reg * np.eye(PIXELS)
    inv = np.linalg.inv(c)
    return lambda q: np.einsum("ij,jk,ik->i", q / 16.0 - mu, inv, q / 16.0 - mu)


def split(train_px, train_y, normal):
    good = train_px[np.isin(train_y, normal)]
    held = np.arange(len(good)) % HOLD_OUT == HOLD_OUT - 1
    return good[~held], good[held]


def study():
    train_px, train_y = load("optdigits.tra")
    test_px, test_y = load("optdigits.tes")
    print("float AUROC, test digits: mean (worst) of 5 training seeds for the autoencoder")
    print("%-9s %-22s" % ("normal", "detector") + "".join("%-17s" % k for k in KINDS))
    for normal in (range(0, 5), range(5, 10)):
        fit_px, _ = split(train_px, train_y, list(normal))
        sets = test_sets(test_px, test_y, list(normal))
        name = f"{normal[0]} to {normal[-1]}"
        runs = []
        for seed in range(1, 6):
            model = train(fit_px, seed)
            s = [float_scores(model, x) for x in sets]
            runs.append([auroc(s[0], a) for a in s[1:]])
        runs = np.array(runs)
        print("%-9s %-22s" % (name, "autoencoder")
              + "".join("%.3f (%.3f)    " % (m, w) for m, w in zip(runs.mean(axis=0), runs.min(axis=0))), flush=True)
        for label, full in (("full Gaussian", True), ("diagonal Gaussian", False)):
            g = gaussian(fit_px, full)
            s = [g(x) for x in sets]
            print("%-9s %-22s" % (name, label) + "".join("%-17.3f" % auroc(s[0], a) for a in s[1:]), flush=True)


def fnv1a(values):
    h = 2166136261
    for v in values:
        h = ((h ^ (int(v) & 0xFF)) * 16777619) & 0xFFFFFFFF
    return h


def main():
    tf.config.experimental.enable_op_determinism()
    train_px, train_y = load("optdigits.tra")
    test_px, test_y = load("optdigits.tes")
    normal = list(range(5))
    fit_px, held_px = split(train_px, train_y, normal)
    model = train(fit_px, SEED)
    sets = test_sets(test_px, test_y, normal)
    scores = [float_scores(model, x) for x in sets]
    float_auroc = [auroc(scores[0], a) for a in scores[1:]]
    print(f"{len(fit_px)} digits to fit, {len(held_px)} held out; test sets {[len(x) for x in sets]}")
    print("float AUROC: " + ", ".join(f"{k} {a:.3f}" for k, a in zip(KINDS, float_auroc)))

    calib = (fit_px / 16.0).astype(np.float32)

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
    tflite_path = os.path.join(HERE, "models", "autoencoder_digits_int8.tflite")
    with open(tflite_path, "wb") as f:
        f.write(blob)
    layers, gen = tt.import_tflite_model_with_code(
        tflite_path, os.path.join(HERE, "weights.hpp"), os.path.join(HERE, "model.hpp"), NAMESPACE,
        reconstruction=True)
    print(f"{len(layers)} layers: {[l.op_type for l in layers]}")
    print(f"arena {gen.plan.arena_size} B, weights {gen.weight_bytes} B, reconstruction {gen.reconstruction}")

    first = layers[0]
    table = np.array([max(-128, min(127, tt.tflite_round(float(np.float32(p / 16.0) / np.float32(first.input_scale)))
                                    + first.input_zp)) for p in range(17)])

    # TFLM's outputs for every test image, and the scores they give.
    interp = tflm_runtime.Interpreter.from_bytes(blob)
    hashes, int8_scores = [], []
    for images in sets:
        q = table[images]
        out = []
        for x in q:
            interp.set_input(x.astype(np.int8).reshape(1, PIXELS), 0)
            interp.invoke()
            out.append(np.array(interp.get_output(0)).reshape(-1).astype(np.int64))
            hashes.append(fnv1a(out[-1]))
        int8_scores.append(cg.reconstruction_scores(q, np.array(out), *gen.reconstruction)[0])
    score_sums = [int(s.sum()) for s in int8_scores]
    print("int8 AUROC:  " + ", ".join(f"{k} {auroc(int8_scores[0], a):.3f}" for k, a in zip(KINDS, int8_scores[1:])))

    def arr(name, values, ctype, per_line=12, fmt=str):
        rows = [", ".join(fmt(v) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
        return f"    constexpr {ctype} {name}[{len(values)}] = {{\n        " + ",\n        ".join(rows) + "\n    };\n"

    with open(os.path.join(HERE, "reference.hpp"), "w") as f:
        f.write(tt.ti.copyright_block("examples/tflite_autoencoder_digits_int8/train.py")
                + "\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\n"
                f"namespace {NAMESPACE} {{\n"
                "    // Pixel value 0..16 -> the model's int8 input grid.\n"
                + arr("kPixelToInput", table.tolist(), "int8_t", 17)
                + "    // Images per test set: normal digits, then each kind of anomaly.\n"
                + arr("kSetSize", [len(x) for x in sets], "std::size_t")
                + "    // The seeds of the three kinds of damage.\n"
                + arr("kDefectSeed", DEFECT_SEEDS, "uint32_t", fmt=lambda v: f"{v}u")
                + "    // FNV-1a of TFLM's int8 outputs, image by image, set after set.\n"
                + arr("kTflmOutputHash", hashes, "uint32_t", 6, lambda v: f"0x{v:08X}u")
                + "    // The sum of the reconstruction errors train.py computes from TFLM's\n"
                  "    // outputs, per set.\n"
                + arr("kScoreSum", score_sums, "uint64_t")
                + "    // The float model's AUROC for each kind of anomaly.\n"
                + arr("kFloatAuroc", float_auroc, "double", fmt=lambda v: f"{v:.6f}")
                + f"}} // namespace {NAMESPACE}\n")


if __name__ == "__main__":
    if "--study" in sys.argv[1:]:
        study()
    else:
        main()
