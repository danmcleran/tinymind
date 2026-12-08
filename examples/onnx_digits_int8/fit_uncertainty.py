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
"""

"""Fit the temporal uncertainty combiner for the --uncertainty study.

Reads the frames `onnx_digits_int8 --uncertainty-train` wrote (training
digits only), recomputes every frame's four features with the bit-exact
Python mirror in apps/uncertainty and checks them against the ones the C++
tracker computed, fits the logistic combiner on frames labelled wrong, and
writes uncertainty_combiner.hpp. Needs numpy (use the importer's venv).
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "apps", "uncertainty"))
import tinymind_uncertainty as tu  # noqa: E402

CLASSES = 10
FEATURES = 256
FEATURE_ZERO_POINT = -128


def main():
    path = os.path.join(HERE, "output", "onnx_digits_int8_uncertainty_train.csv")
    data = np.loadtxt(path, delimiter=",", dtype=np.int64)
    start, wrong, confidence = data[:, 0], data[:, 1], data[:, 2]
    probabilities = data[:, 3:3 + CLASSES]
    features = data[:, 3 + CLASSES:3 + CLASSES + FEATURES]
    device = data[:, 3 + CLASSES + FEATURES:]

    mirror = tu.stream_features(probabilities, features, start.astype(bool), -128, FEATURE_ZERO_POINT, confidence)
    mismatched = int(np.any(mirror != device, axis=1).sum())
    print("%d frames, %d wrong; features from the mirror differ from the device's on %d frames"
          % (len(data), int(wrong.sum()), mismatched))
    if mismatched:
        return 1

    weights, bias = tu.fit_combiner(device, wrong)
    wq, bq = tu.quantize_combiner(weights, bias)
    scores = [tu.score(row, wq, bq) for row in device]
    print("training frames: AUROC temporal %.4f, margin alone %.4f" % (tu.auroc(scores, wrong), tu.auroc(confidence, wrong)))
    print("weights (disagreement, drift, flips, confidence) %s, bias %d" % (wq, bq))
    with open(os.path.join(HERE, "uncertainty_combiner.hpp"), "w") as f:
        f.write(tu.emit_cpp(wq, bq))
    print("wrote uncertainty_combiner.hpp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
