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

"""Tests for tinymind_features: the Python mirror against cpp/qfeatures.hpp,
bit for bit, by compiling the header into small drivers. Run with
`make test` (numpy and a host g++)."""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tinymind_features as tf  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GXX = shutil.which("g++")

TIME_DRIVER = r"""
#include "qfeatures.hpp"
#include <cstdio>
#include <vector>
int main()
{
    int count;
    if (std::scanf("%d", &count) != 1) return 1;
    const tinymind::QTimeStats<TS_N, TS_F> stats = {};
    std::vector<int16_t> x(TS_N);
    for (int w = 0; w < count; ++w)
    {
        for (int i = 0; i < TS_N; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) return 2;
            x[i] = static_cast<int16_t>(v);
        }
        tinymind::QTimeStatsResult r;
        stats.forward(x.data(), r);
        std::printf("%d %d %d %d %d %d %d %d %u\n", r.mean, r.rms, r.stddev, r.peak, r.peak_to_peak,
                    r.crest, r.skewness, r.kurtosis, r.zero_crossings);
    }
    return 0;
}
"""

BAND_DRIVER = r"""
#include "qfeatures.hpp"
#include "qcalibration.hpp"
#include <cstdio>
#include <vector>
int main()
{
    int count, firstBin, lastBin, logFloor;
    if (std::scanf("%d %d %d %d", &count, &firstBin, &lastBin, &logFloor) != 4) return 1;
    static int16_t window[BE_N];
    static int16_t twiddleCos[BE_N / 2];
    static int16_t twiddleSin[BE_N / 2];
    static uint16_t edges[BE_B + 1];
    static uint16_t start[BE_B];
    static uint16_t length[BE_B];
    tinymind::buildQHannWindow(BE_N, window);
    tinymind::buildQFFTTwiddles(BE_N, twiddleCos, twiddleSin);
    for (int i = 0; i <= BE_B; ++i)
    {
        int v;
        if (std::scanf("%d", &v) != 1) return 2;
        edges[i] = static_cast<uint16_t>(v);
    }
    tinymind::buildQBandsFromEdges(edges, BE_B, start, length);
    const tinymind::QBandEnergies<BE_N, BE_B, BE_F> bands = {window, twiddleCos, twiddleSin, start, length,
        static_cast<uint16_t>(firstBin), static_cast<uint16_t>(lastBin), static_cast<int16_t>(logFloor)};
    tinymind::QSpectrumWorkspace<BE_N> workspace;
    std::vector<int16_t> x(BE_N);
    int16_t out[BE_B];
    for (int f = 0; f < count; ++f)
    {
        for (int i = 0; i < BE_N; ++i)
        {
            int v;
            if (std::scanf("%d", &v) != 1) return 3;
            x[i] = static_cast<int16_t>(v);
        }
        tinymind::QSpectralSummary s;
        bands.forward(x.data(), out, s, workspace);
        for (int b = 0; b < BE_B; ++b) std::printf("%d ", out[b]);
        std::printf("%d %u %u\n", s.broadband, s.peak_bin, s.centroid);
    }
    return 0;
}
"""

TABLE_DRIVER = r"""
#include "qfeatures.hpp"
#include "qcalibration.hpp"
#include <cstdio>
int main()
{
    static int16_t window[TB_N];
    static int16_t c[TB_N / 2];
    static int16_t s[TB_N / 2];
    tinymind::buildQHannWindow(TB_N, window);
    tinymind::buildQFFTTwiddles(TB_N, c, s);
    for (int i = 0; i < TB_N; ++i) std::printf("%d ", window[i]);
    std::printf("\n");
    for (int i = 0; i < TB_N / 2; ++i) std::printf("%d %d ", c[i], s[i]);
    std::printf("\n");
    uint16_t edges[TB_B + 1];
    tinymind::buildQLogSpacedBandEdges(TB_FIRST, TB_END, TB_B, edges);
    for (int i = 0; i <= TB_B; ++i) std::printf("%d ", edges[i]);
    std::printf("\n");
    static const double hz[6] = {0.0, 12.5, 30.0, 333.3, 1000.0, 1e6};
    uint16_t hzEdges[6];
    tinymind::buildQBandEdgesFromHz(TB_N, 3200.0, hz, 6, hzEdges);
    for (int i = 0; i < 6; ++i) std::printf("%d ", hzEdges[i]);
    std::printf("\n");
    return 0;
}
"""

HZ_EDGES = [0.0, 12.5, 30.0, 333.3, 1000.0, 1e6]


HANN_DRIVER = r"""
#include <cstdio>
#include <vector>
#include "qmel.hpp"
int main()
{
    for (std::size_t n = 1; n <= 9; ++n)
    {
        for (int periodic = 0; periodic < 2; ++periodic)
        {
            std::vector<int16_t> window(n);
            tinymind::buildQHannWindow(n, window.data(), periodic != 0);
            for (std::size_t i = 0; i < n; ++i)
            {
                std::printf("%d ", window[i]);
            }
            std::printf("\n");
        }
    }
}
"""


def build(source: str, defines: dict, directory: str, name: str) -> str:
    path = os.path.join(directory, name + ".cpp")
    with open(path, "w", encoding="ascii") as f:
        f.write(source)
    exe = os.path.join(directory, name)
    flags = ["-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1"]
    flags += [f"-D{k}={v}" for k, v in defines.items()]
    subprocess.run([GXX, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    "-I" + os.path.join(REPO, "cpp"), "-I" + os.path.join(REPO, "cpp", "include"),
                    *flags, "-o", exe, path], check=True)
    return exe


def run(exe: str, text: str) -> list[list[int]]:
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout
    return [[int(v) for v in line.split()] for line in out.strip().splitlines()]


def random_windows(rng: np.random.Generator, count: int, n: int) -> np.ndarray:
    """Noise, tones, impulses and offsets at levels from full scale down to
    a few LSB, plus the int16 rails and constant windows."""
    rows = []
    for i in range(count):
        kind = i % 7
        level = 32767.0 * 10.0 ** (-rng.uniform(0.0, 4.0))
        offset = rng.uniform(-1.0, 1.0) * (32767.0 - level)
        t = np.arange(n)
        if kind == 0:
            s = rng.standard_normal(n)
        elif kind == 1:
            s = np.sin(2 * np.pi * rng.uniform(0.5, n / 3) * t / n + rng.uniform(0, 6.3))
        elif kind == 2:
            s = 0.1 * rng.standard_normal(n) + (rng.random(n) < 0.02) * 3 * rng.standard_normal(n)
        elif kind == 3:
            s = rng.random(n) - 0.5
        elif kind == 4:
            rows.append(np.where(t % 2 == 0, -32768, 32767))
            continue
        elif kind == 5:
            rows.append(np.full(n, int(rng.integers(-32768, 32768))))
            continue
        else:
            s = np.abs(rng.standard_normal(n)) ** 3
        s = s / max(np.max(np.abs(s)), 1e-12)
        rows.append(np.clip(np.round(offset + s * level), -32768, 32767))
    return np.array(rows, dtype=np.int64)


def frames_text(frames: np.ndarray) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in frames)


@unittest.skipIf(GXX is None, "needs g++")
class MirrorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tinymind_features_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_time_stats_bit_exact(self):
        rng = np.random.default_rng(1)
        for n, frac, count in ((2, 8, 70), (5, 0, 140), (64, 14, 210), (200, 8, 280), (256, 8, 280),
                               (4096, 10, 35), (16384, 14, 14)):
            with self.subTest(n=n, frac=frac):
                exe = build(TIME_DRIVER, {"TS_N": n, "TS_F": frac}, self.tmp, f"time_{n}_{frac}")
                windows = random_windows(rng, count, n)
                got = run(exe, f"{count}\n" + frames_text(windows))
                want = tf.time_stats_batch(windows, frac).tolist()
                self.assertEqual(got, want)

    def test_band_energies_bit_exact(self):
        rng = np.random.default_rng(2)
        for n, bands, frac, first, last, edges in (
                (256, 16, 8, 1, 127, tf.log_spaced_band_edges(1, 128, 16)),
                (64, 4, 10, 0, 32, [0, 3, 9, 20, 33]),
                (1024, 8, 6, 2, 500, tf.log_spaced_band_edges(2, 501, 8)),
                (4, 1, 8, 0, 2, [0, 3])):
            with self.subTest(n=n, bands=bands, frac=frac):
                exe = build(BAND_DRIVER, {"BE_N": n, "BE_B": bands, "BE_F": frac}, self.tmp, f"band_{n}_{frac}")
                frames = random_windows(rng, 140, n)
                frames[0] = 0
                log_floor = -3000
                header = f"{len(frames)} {first} {last} {log_floor}\n" + " ".join(str(int(e)) for e in edges)
                got = run(exe, header + "\n" + frames_text(frames))
                start, length = tf.bands_from_edges(edges)
                be = tf.BandEnergies(n, start, length, first, last, log_floor=log_floor, log_frac_bits=frac)
                log_energy, broadband, peak_bin, centroid = be(frames)
                want = np.column_stack([log_energy, broadband, peak_bin, centroid]).tolist()
                self.assertEqual(got, want)

    def test_short_hann_windows_bit_exact(self):
        exe = build(HANN_DRIVER, {}, self.tmp, "hann")
        want = [tf.hann_window(n, periodic).tolist() for n in range(1, 10) for periodic in (False, True)]
        self.assertEqual(run(exe, ""), want)
        self.assertEqual(want[:2], [[32767], [32767]])  # as torch.hann_window(1)

    def test_tables_bit_exact(self):
        for n, bands, first, end in ((256, 16, 1, 128), (1024, 24, 2, 400), (64, 3, 1, 33)):
            with self.subTest(n=n, bands=bands):
                exe = build(TABLE_DRIVER, {"TB_N": n, "TB_B": bands, "TB_FIRST": first, "TB_END": end},
                            self.tmp, f"tables_{n}")
                window, twiddles, edges, hz_edges = run(exe, "")
                self.assertEqual(window, tf.hann_window(n).tolist())
                c, s = tf.fft_twiddles(n)
                self.assertEqual(twiddles, np.column_stack([c, s]).ravel().tolist())
                self.assertEqual(edges, tf.log_spaced_band_edges(first, end, bands).tolist())
                self.assertEqual(hz_edges, tf.band_edges_from_hz(n, 3200.0, HZ_EDGES).tolist())

    def test_unusable_band_edges_are_refused(self):
        for rate in (0.0, -3200.0, math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "sample rate"):
                tf.band_edges_from_hz(64, rate, [0.0, 100.0])
        for hz in ([100.0, 99.0], [math.nan, 100.0], [0.0, math.nan]):
            with self.assertRaisesRegex(ValueError, "band edge"):
                tf.band_edges_from_hz(64, 3200.0, hz)
        self.assertEqual(tf.band_edges_from_hz(64, 6400.0, [-math.inf, -1.0, 100.0, 100.0, math.inf]).tolist(),
                         [0, 0, 1, 1, 33])
        self.assertEqual(tf.band_edges_from_hz(262144, 1.0, [100.0]).tolist(), [65535])

    def test_impossible_band_tables_are_refused(self):
        for first, end, bands in ((1, 33, 0), (0, 33, 4), (3, 5, 4), (5, 3, 1), (1, 65536, 4)):
            with self.assertRaises(ValueError):
                tf.log_spaced_band_edges(first, end, bands)
        self.assertEqual(tf.log_spaced_band_edges(3, 7, 4).tolist(), [3, 4, 5, 6, 7])
        with self.assertRaises((ValueError, ZeroDivisionError)):
            tf.band_edges_from_hz(64, 0.0, [0.0, 100.0])

    def test_time_stats_match_scipy_definitions(self):
        # The fields' float definitions (scipy.stats.skew and kurtosis with
        # their defaults), within the output's rounding.
        rng = np.random.default_rng(3)
        for window in random_windows(rng, 70, 300):
            with self.subTest():
                if window.min() == window.max():
                    continue
                r = tf.time_stats(window, 10)
                x = window.astype(np.float64)
                d = x - x.mean()
                m2 = np.mean(d ** 2)
                expect = {
                    "mean": x.mean(), "rms": np.sqrt(np.mean(x ** 2)), "stddev": np.sqrt(m2),
                    "peak": np.max(np.abs(d)), "peak_to_peak": x.max() - x.min(),
                    "crest": np.max(np.abs(d)) / np.sqrt(m2),
                    "skewness": np.mean(d ** 3) / m2 ** 1.5, "kurtosis": np.mean(d ** 4) / m2 ** 2 - 3.0,
                }
                for field, value in expect.items():
                    self.assertLessEqual(abs(getattr(r, field) / 1024.0 - value), 0.51 / 1024 + 1e-6 * abs(value),
                                         field)

    def test_write_tables_header_compiles(self):
        start, length = tf.bands_from_edges(tf.log_spaced_band_edges(1, 64, 6))
        be = tf.BandEnergies(128, start, length, 1, 63)
        path = os.path.join(self.tmp, "tables.hpp")
        tf.write_tables_header(path, be, prefix="kVibe")
        source = os.path.join(self.tmp, "use_tables.cpp")
        with open(source, "w", encoding="ascii") as f:
            f.write('#include "qfeatures.hpp"\n#include "tables.hpp"\n'
                    "int main() { const tinymind::QBandEnergies<128, 6> b = {kVibeWindow, kVibeTwiddleCos, "
                    "kVibeTwiddleSin, kVibeBandStart, kVibeBandLength, 1, 63, -32768}; (void)b; return 0; }\n")
        subprocess.run([GXX, "-std=c++14", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(REPO, "cpp"),
                        "-I" + self.tmp, "-o", os.path.join(self.tmp, "use_tables"), source], check=True)


if __name__ == "__main__":
    unittest.main()
