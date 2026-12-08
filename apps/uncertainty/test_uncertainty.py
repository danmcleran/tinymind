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

"""Tests for tinymind_uncertainty: the Python mirror against the C++ header,
bit for bit, and the fitted combiner. Run with `make test` (numpy and a host
g++)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tinymind_uncertainty as tu  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GXX = shutil.which("g++")

DRIVER = r"""
#include "quncertainty.hpp"
#include <cstdio>
#include <vector>
#ifndef UNC_EXTRA_HEADER
#define UNC_EXTRA_HEADER 0
#endif
#if UNC_EXTRA_HEADER
#include "combiner.hpp"
#endif
int main()
{
    tinymind::QTemporalUncertainty<UNC_C, UNC_F, UNC_T> t;
    int pz, fz, n;
    int w[4];
    int b;
    if (std::scanf("%d %d %d %d %d %d %d %d", &pz, &fz, &w[0], &w[1], &w[2], &w[3], &b, &n) != 8) return 1;
    t.init(pz, fz);
#if UNC_EXTRA_HEADER
    t.setCombiner(kUncertaintyWeights, kUncertaintyBias);
#else
    const int32_t weights[4] = {w[0], w[1], w[2], w[3]};
    t.setCombiner(weights, b);
#endif
    std::vector<UNC_T> p(UNC_C), f(UNC_F ? UNC_F : 1);
    for (int i = 0; i < n; ++i)
    {
        int reset, v, confidence;
        if (std::scanf("%d %d", &reset, &confidence) != 2) return 2;
        if (reset) t.reset();
        for (int k = 0; k < UNC_C; ++k) { if (std::scanf("%d", &v) != 1) return 3; p[k] = static_cast<UNC_T>(v); }
        for (int k = 0; k < UNC_F; ++k) { if (std::scanf("%d", &v) != 1) return 4; f[k] = static_cast<UNC_T>(v); }
        std::size_t pred = 0;
        const uint32_t c = (confidence < 0) ? t.kConfidenceFromProbabilities : static_cast<uint32_t>(confidence);
        const typename tinymind::QTemporalUncertainty<UNC_C, UNC_F, UNC_T>::Scores s = t.observe(p.data(), UNC_F ? f.data() : 0, &pred, c);
        std::printf("%zu %u %u %u %u %d %u\n", pred, s.disagreement, s.drift, s.flips, s.confidence, t.logitQ12(s), t.score(s));
    }
    return 0;
}
"""


def random_stream(rng, n, classes, nfeat, bits):
    """Softmax-like outputs in runs, so lags both agree and differ."""
    span, zero = (256, -128) if bits == 8 else (32768, 0)
    lo, hi = (-128, 127) if bits == 8 else (-32768, 32767)
    probs = np.zeros((n, classes), dtype=np.int64)
    feats = np.zeros((n, max(nfeat, 1)), dtype=np.int64)
    current = None
    for t in range(n):
        if current is None or rng.random() < 0.4:
            w = rng.exponential(size=classes) ** 3
            current = np.minimum(np.round(w / w.sum() * span).astype(np.int64) + zero, span - 1 + zero)
        probs[t] = current
        if nfeat:
            feats[t] = rng.integers(lo, hi + 1, size=nfeat)
    starts = rng.random(n) < 0.03
    return probs, (feats if nfeat else None), starts


@unittest.skipIf(GXX is None, "no host g++")
class MirrorMatchesHeader(unittest.TestCase):
    def run_driver(self, classes, nfeat, bits, probs, feats, starts, pz, fz, w, b, header=None, confidence=None):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "driver.cpp")
            exe = os.path.join(d, "driver")
            with open(src, "w") as f:
                f.write(DRIVER)
            flags = ["-DUNC_C=%d" % classes, "-DUNC_F=%d" % nfeat,
                     "-DUNC_T=%s" % ("int8_t" if bits == 8 else "int16_t")]
            if header is not None:
                with open(os.path.join(d, "combiner.hpp"), "w") as f:
                    f.write(header)
                flags.append("-DUNC_EXTRA_HEADER=1")
            subprocess.run([GXX, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                            "-I", os.path.join(REPO, "cpp"), "-I", d] + flags + [src, "-o", exe],
                           check=True)
            lines = ["%d %d %d %d %d %d %d %d" % (pz, fz, w[0], w[1], w[2], w[3], b, len(probs))]
            for t in range(len(probs)):
                c = -1 if confidence is None or confidence[t] < 0 else int(confidence[t])
                row = [int(starts[t]), c] + [int(v) for v in probs[t]]
                if nfeat:
                    row += [int(v) for v in feats[t]]
                lines.append(" ".join(str(v) for v in row))
            out = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
        return [[int(v) for v in line.split()] for line in out.stdout.strip().split("\n")]

    def check(self, seed, classes, nfeat, bits, pz, fz):
        rng = np.random.default_rng(seed)
        probs, feats, starts = random_stream(rng, 300, classes, nfeat, bits)
        w = [int(v) for v in rng.integers(-40000, 40000, size=4)]
        b = int(rng.integers(-30000, 30000))
        # A caller-supplied confidence on about a third of the frames.
        confidence = np.where(rng.random(len(probs)) < 0.33, rng.integers(0, 70000, size=len(probs)), -1)
        got = self.run_driver(classes, nfeat, bits, probs, feats, starts, pz, fz, w, b, confidence=confidence)
        tracker = tu.TemporalTracker(pz, fz)
        for t in range(len(probs)):
            if starts[t]:
                tracker.reset()
            c = None if confidence[t] < 0 else int(confidence[t])
            s, pred = tracker.observe(probs[t], None if feats is None else feats[t], c)
            want = [pred] + s + [tu.logit_q12(s, w, b), tu.score(s, w, b)]
            self.assertEqual(got[t], want, "frame %d" % t)

    def test_int8_with_features(self):
        self.check(1, 10, 16, 8, -128, -5)

    def test_int8_without_features(self):
        self.check(2, 3, 0, 8, -128, 0)

    def test_int16_with_features(self):
        self.check(3, 12, 64, 16, 0, 0)

    def test_emitted_header_compiles_and_matches(self):
        rng = np.random.default_rng(4)
        probs, feats, starts = random_stream(rng, 60, 5, 4, 8)
        wq, bq = [12345, -2048, 8192, 20000], -9000
        got = self.run_driver(5, 4, 8, probs, feats, starts, -128, 0, [0, 0, 0, 0], 0,
                              header=tu.emit_cpp(wq, bq))
        x = tu.stream_features(probs, feats, starts, -128, 0)
        self.assertEqual([row[-1] for row in got], [tu.score(r, wq, bq) for r in x])


class Primitives(unittest.TestCase):
    def test_log2_and_sigmoid(self):
        for x in list(range(1, 5000)) + [2 ** 40 + 12345, 2 ** 63 + 99]:
            self.assertLess(abs(tu.log2_q16(x) / 65536 - np.log2(float(x))), 6e-5)
        for z in range(-40000, 40001, 7):
            self.assertLess(abs(tu.sigmoid_q16(z) / 65536 - 1 / (1 + np.exp(-z / 4096))), 8e-4)

    def test_auroc(self):
        self.assertEqual(tu.auroc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(tu.auroc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)
        self.assertEqual(tu.auroc([4, 3, 2, 1], [0, 0, 1, 1]), 0.0)


class FittedCombiner(unittest.TestCase):
    def synthetic(self, seed, n=3000):
        """Frames whose errors come with unstable outputs: confidence alone
        separates them a little, the temporal features more."""
        rng = np.random.default_rng(seed)
        classes = 4
        probs = np.zeros((n, classes), dtype=np.int64)
        feats = np.zeros((n, 8), dtype=np.int64)
        labels = np.zeros(n, dtype=np.int64)
        base = rng.integers(-60, 60, size=8)
        cls = 0
        bad = False
        for t in range(n):
            if rng.random() < 0.05:
                bad = not bad
            if bad:
                cls = int(rng.integers(classes))
            elif rng.random() < 0.02:
                cls = int(rng.integers(classes))
            top = rng.uniform(0.45, 0.9) if bad else rng.uniform(0.5, 0.95)
            p = np.full(classes, (1 - top) / (classes - 1))
            p[cls] = top
            probs[t] = np.minimum(np.round(p * 256).astype(np.int64) - 128, 127)
            noise = 60 if bad else 8
            feats[t] = np.clip(base + rng.integers(-noise, noise + 1, size=8), -128, 127)
            labels[t] = int(bad and rng.random() < 0.8)
        return probs, feats, labels

    def test_fit_beats_confidence_alone_and_survives_quantization(self):
        probs, feats, labels = self.synthetic(5)
        x = tu.stream_features(probs, feats)
        w, b = tu.fit_combiner(x, labels)
        wq, bq = tu.quantize_combiner(w, b)
        float_scores = 1 / (1 + np.exp(-(x / 65536.0) @ w - b))
        int_scores = [tu.score(r, wq, bq) for r in x]
        a_conf = tu.auroc(x[:, 3], labels)
        a_float = tu.auroc(float_scores, labels)
        a_int = tu.auroc(int_scores, labels)
        self.assertGreater(a_float, a_conf + 0.1)
        self.assertLess(abs(a_int - a_float), 0.01)

        # Held-out frames from another seed keep the gain.
        p2, f2, l2 = self.synthetic(6)
        x2 = tu.stream_features(p2, f2)
        self.assertGreater(tu.auroc([tu.score(r, wq, bq) for r in x2], l2), tu.auroc(x2[:, 3], l2) + 0.1)

    def test_small_spread_feature_is_not_shrunk(self):
        # The informative feature sits near 1 with a small spread, like a
        # confidence; a second one is wide and only weakly informative. A
        # penalty on raw-scale weights would shrink the first to nothing.
        rng = np.random.default_rng(9)
        n = 20000
        y = (rng.random(n) < 0.1).astype(np.int64)
        x = np.zeros((n, 4), dtype=np.int64)
        x[:, 3] = np.clip(np.round((0.95 + 0.01 * rng.standard_normal(n) + 0.02 * y) * 65536), 0, 65536)
        x[:, 0] = np.clip(np.round((0.5 + 0.25 * rng.standard_normal(n) + 0.05 * y) * 65536), 0, 65536)
        w, b = tu.fit_combiner(x, y)
        fitted = tu.auroc((x / 65536.0) @ w + b, y)
        self.assertGreater(fitted, tu.auroc(x[:, 3], y) - 0.005)
        self.assertGreater(w[3], 10.0)

    def test_constant_feature_gets_no_weight(self):
        probs, _, labels = self.synthetic(7, 800)
        x = tu.stream_features(probs, None)
        w, _ = tu.fit_combiner(x, labels)
        self.assertEqual(w[1], 0.0)

    def test_cli_writes_a_header(self):
        probs, feats, labels = self.synthetic(8, 600)
        with tempfile.TemporaryDirectory() as d:
            npz = os.path.join(d, "frames.npz")
            out = os.path.join(d, "c.hpp")
            np.savez(npz, probabilities=probs, features=feats, labels=labels)
            self.assertEqual(tu.main([npz, "-o", out]), 0)
            with open(out) as f:
                text = f.read()
        self.assertIn("kUncertaintyWeights[4]", text)
        self.assertIn("kUncertaintyBias", text)


if __name__ == "__main__":
    unittest.main()
