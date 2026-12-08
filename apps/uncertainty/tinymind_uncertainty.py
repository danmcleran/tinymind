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

"""Fit the combiner of tinymind's temporal uncertainty score.

cpp/quncertainty.hpp's QTemporalUncertainty turns each frame of a classifier
stream into four integer features (Q16): how much the probabilities disagree
with those 1, 2 and 4 frames back (Jensen-Shannon divergence), how far the
feature vector has drifted at the same lags (cosine), how often the predicted
class flipped, and 1 - the largest probability. A logistic map with integer
weights (Q12) turns them into a score in [0, 255].

This module mirrors those integer computations exactly, so features computed
here are the ones the device computes, fits the logistic map by Newton's
method on frames labelled 1 (the prediction was wrong, or the frame is out of
distribution) or 0, quantizes it, and writes the weights as C++.

    python tinymind_uncertainty.py frames.npz -o uncertainty_combiner.hpp

frames.npz holds `probabilities` (N x C, the stored softmax output), `labels`
(N, 0 or 1), and optionally `features` (N x F), `stream_start` (N, true where
a new stream begins, as after tracker.reset()), `probability_zero_point`
(default -128), `feature_zero_point` (default 0) and `confidence` (N, a Q16
single-frame score that replaces 1 - p_max, as passed to observe()).

numpy only.
"""

import argparse
import sys
from math import isqrt

import numpy as np

LOG2_MANTISSA_Q16 = [
    0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248,
    17484, 18704, 19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109,
    31178, 32234, 33279, 34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196,
    43137, 44068, 44990, 45904, 46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911,
    53751, 54584, 55410, 56229, 57040, 57845, 58643, 59434, 60219, 60997, 61769, 62534,
    63294, 64047, 64794]

SIGMOID_Q16 = [
    32768, 36843, 40793, 44511, 47911, 50941, 53581, 55834, 57724, 59287, 60565,
    61598, 62428, 63090, 63615, 64030, 64357, 64614, 64816, 64974, 65097, 65194,
    65269, 65328, 65374, 65410, 65438, 65459, 65476, 65489, 65500, 65508, 65514]

LAGS = (1, 2, 4)
LAG_WEIGHTS = (4, 2, 1)
FEATURE_NAMES = ("disagreement", "drift", "flips", "confidence")
INT32_MAX = 0x7FFFFFFF


def _tdiv(a, b):
    """C++ integer division: truncates toward zero."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def log2_q16(x):
    """qLog2Q16."""
    x = int(x)
    if x <= 1:
        return 0
    e = x.bit_length() - 1
    y = (x >> (e - 40)) if e >= 40 else (x << (40 - e))
    f = y - (1 << 40)
    index = f >> 34
    rest = (f >> 18) & 0xFFFF
    lo = LOG2_MANTISSA_Q16[index]
    hi = 65536 if index == 63 else LOG2_MANTISSA_Q16[index + 1]
    return (e << 16) + lo + (((hi - lo) * rest + 32768) >> 16)


def sigmoid_q16(z):
    """qSigmoidQ16, z in Q12."""
    z = int(z)
    magnitude = abs(z)
    if magnitude >= (32 << 10):
        s = SIGMOID_Q16[32]
    else:
        index, rest = magnitude >> 10, magnitude & 1023
        lo, hi = SIGMOID_Q16[index], SIGMOID_Q16[index + 1]
        s = lo + (((hi - lo) * rest + 512) >> 10)
    return 65536 - s if z < 0 else s


def _masses(values, zero_point):
    a = [max(0, int(v) - zero_point) for v in values]
    total = sum(a)
    if total == 0:
        return None, 0
    m = [((x << 16) + (total >> 1)) // total for x in a]
    return m, sum(m)


def _entropy_q16(masses, total):
    if total == 0:
        return 0
    log_total = log2_q16(total)
    mean = (sum(m * log2_q16(m) for m in masses) + (total >> 1)) // total
    return 0 if mean >= log_total else log_total - mean


def jensen_shannon_q16(p, q, zero_point):
    """qJensenShannonQ16."""
    a, ta = _masses(p, zero_point)
    b, tb = _masses(q, zero_point)
    if ta == 0 or tb == 0:
        return 0
    mixed = _entropy_q16([x + y for x, y in zip(a, b)], ta + tb)
    own = (_entropy_q16(a, ta) + _entropy_q16(b, tb) + 1) >> 1
    return min(max(mixed - own, 0), 65536)


def cosine_drift_q16(a, b, zero_point):
    """qCosineDriftQ16."""
    dot = norm_a = norm_b = 0
    for x, y in zip(a, b):
        x, y = int(x) - zero_point, int(y) - zero_point
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0 or norm_b == 0:
        return 0 if norm_a == norm_b else 32768
    while norm_a >= (1 << 31) or norm_b >= (1 << 31):
        norm_a >>= 2
        norm_b >>= 2
        dot = _tdiv(dot, 4)
    product = norm_a * norm_b
    k = 0
    while product < (1 << 60):
        product <<= 2
        k += 1
    length = isqrt(product)
    cos = min(max(_tdiv(dot * (1 << k) * 65536, length), -65536), 65536)
    return (65536 - cos) >> 1


class TemporalTracker:
    """QTemporalUncertainty: observe() returns the four Q16 features."""

    def __init__(self, probability_zero_point=-128, feature_zero_point=0):
        self.pz = probability_zero_point
        self.fz = feature_zero_point
        self.history = []

    def reset(self):
        self.history = []

    def observe(self, probabilities, features=None, confidence=None):
        """confidence: an optional Q16 single-frame score that replaces
        1 - p_max, as observe()'s confidenceQ16 does."""
        probabilities = [int(v) for v in probabilities]
        predicted = max(range(len(probabilities)), key=lambda i: (probabilities[i], -i))
        total = sum(max(0, v - self.pz) for v in probabilities)
        best = max(0, probabilities[predicted] - self.pz)
        if confidence is not None:
            confidence = min(int(confidence), 65536)
        else:
            confidence = 65536 if total == 0 else ((total - best) * 65536 + (total >> 1)) // total
        sums = [0, 0, 0]
        weight_sum = 0
        for lag, w in zip(LAGS, LAG_WEIGHTS):
            if lag > len(self.history):
                break
            back_p, back_f, back_pred = self.history[-lag]
            weight_sum += w
            sums[0] += w * jensen_shannon_q16(probabilities, back_p, self.pz)
            if features is not None and len(features):
                sums[1] += w * cosine_drift_q16(features, back_f, self.fz)
            if back_pred != predicted:
                sums[2] += w * 65536
        if weight_sum:
            temporal = [(s + (weight_sum >> 1)) // weight_sum for s in sums]
        else:
            temporal = [0, 0, 0]
        self.history.append((probabilities, None if features is None else [int(v) for v in features], predicted))
        if len(self.history) > 4:
            self.history.pop(0)
        return temporal + [confidence], predicted


def logit_q12(scores, weights_q12, bias_q12):
    """QTemporalUncertainty::logitQ12."""
    total = sum(int(w) * int(s) for w, s in zip(weights_q12, scores))
    scaled = ((total + 32768) >> 16) if total >= 0 else -((-total + 32768) >> 16)
    return min(max(scaled + int(bias_q12), -INT32_MAX), INT32_MAX)


def score(scores, weights_q12, bias_q12):
    """QTemporalUncertainty::score, in [0, 255]."""
    return (sigmoid_q16(logit_q12(scores, weights_q12, bias_q12)) * 255 + 32768) >> 16


def stream_features(probabilities, features=None, stream_start=None,
                    probability_zero_point=-128, feature_zero_point=0, confidence=None):
    """The N x 4 integer features the device computes for a run of frames.
    confidence (N, Q16), when given, is passed to every observe()."""
    tracker = TemporalTracker(probability_zero_point, feature_zero_point)
    out = np.zeros((len(probabilities), 4), dtype=np.int64)
    for t in range(len(probabilities)):
        if stream_start is not None and stream_start[t]:
            tracker.reset()
        f = None if features is None else features[t]
        c = None if confidence is None else confidence[t]
        out[t], _ = tracker.observe(probabilities[t], f, c)
    return out


def fit_combiner(features_q16, labels, l2=1e-3, iterations=50):
    """Logistic regression on the features (as fractions) by Newton's method.

    The features are standardized before fitting, so the L2 penalty (l2 per
    frame) weighs every feature alike whatever its spread, and the weights
    are mapped back to the raw features. Returns float weights (4) and bias.
    A feature with no spread (drift when the stream has no feature vectors)
    keeps weight 0."""
    x = np.asarray(features_q16, dtype=np.float64) / 65536.0
    y = np.asarray(labels, dtype=np.float64)
    mean = x.mean(axis=0)
    spread = x.std(axis=0)
    used = spread > 0
    z = (x[:, used] - mean[used]) / spread[used]
    design = np.hstack([z, np.ones((len(x), 1))])
    theta = np.zeros(design.shape[1])
    ridge = l2 * len(x) * np.eye(design.shape[1])
    ridge[-1, -1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-design @ theta))
        gradient = design.T @ (p - y) + ridge @ theta
        hessian = (design * (p * (1 - p))[:, None]).T @ design + ridge + 1e-9 * np.eye(len(theta))
        step = np.linalg.solve(hessian, gradient)
        theta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    weights = np.zeros(4)
    weights[used] = theta[:-1] / spread[used]
    bias = float(theta[-1] - np.sum(theta[:-1] * mean[used] / spread[used]))
    return weights, bias


def quantize_combiner(weights, bias):
    """Weights and bias in Q12, clamped to int32."""
    q = [int(min(max(round(w * 4096), -INT32_MAX), INT32_MAX)) for w in weights]
    return q, int(min(max(round(bias * 4096), -INT32_MAX), INT32_MAX))


def auroc(scores, labels):
    """Area under the ROC curve, ties counted half."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([positive, negative]), kind="mergesort")
    ranks = np.empty(len(order))
    values = np.concatenate([positive, negative])[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) /
                 (len(positive) * len(negative)))


def emit_cpp(weights_q12, bias_q12, name="kUncertainty"):
    """C++ for QTemporalUncertainty::setCombiner(name##Weights, name##Bias)."""
    lines = [
        "// Fitted by apps/uncertainty/tinymind_uncertainty.py. Pass to",
        "// QTemporalUncertainty::setCombiner(%sWeights, %sBias)." % (name, name),
        "// Q12 weights for %s." % ", ".join(FEATURE_NAMES),
        "#pragma once",
        "#include <cstdint>",
        "static const int32_t %sWeights[4] = {%s};" % (name, ", ".join(str(w) for w in weights_q12)),
        "static const int32_t %sBias = %d;" % (name, bias_q12),
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", help=".npz with probabilities, labels and optionally features, stream_start")
    parser.add_argument("-o", "--output", default="uncertainty_combiner.hpp")
    parser.add_argument("--name", default="kUncertainty")
    parser.add_argument("--l2", type=float, default=1e-3)
    args = parser.parse_args(argv)

    data = np.load(args.frames)
    probabilities = data["probabilities"]
    labels = data["labels"]
    features = data["features"] if "features" in data else None
    stream_start = data["stream_start"] if "stream_start" in data else None
    pz = int(data["probability_zero_point"]) if "probability_zero_point" in data else -128
    fz = int(data["feature_zero_point"]) if "feature_zero_point" in data else 0
    confidence = data["confidence"] if "confidence" in data else None

    x = stream_features(probabilities, features, stream_start, pz, fz, confidence)
    weights, bias = fit_combiner(x, labels, args.l2)
    wq, bq = quantize_combiner(weights, bias)
    scores = [score(row, wq, bq) for row in x]
    print("AUROC: combined %.4f, confidence alone %.4f" % (auroc(scores, labels), auroc(x[:, 3], labels)))
    with open(args.output, "w") as f:
        f.write(emit_cpp(wq, bq, args.name))
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
