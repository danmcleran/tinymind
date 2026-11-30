#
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
#

"""Generated MobileNetV3 from a .tflite file: what its squeeze-excite gates
do, per digit, and the test confusion of a model whose every output equals
TFLM's."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

RESULTS = os.path.join(HERE, "output", "tflite_mobilenet_v3_int8.csv")
GATES = os.path.join(HERE, "output", "tflite_mobilenet_v3_int8_gates.csv")
SUMMARY = os.path.join(HERE, "output", "tflite_mobilenet_v3_int8_summary.csv")
GATE_TITLES = ["block 1 gate (after the 3x3 / 2 depthwise, 16 channels)",
               "block 3 gate (after the 5x5 depthwise, 72 channels)"]


def main():
    with open(RESULTS, newline="") as f:
        rows = list(csv.DictReader(f))
    mat = [[0] * 10 for _ in range(10)]
    for r in rows:
        mat[int(r["label"])][int(r["tinymind"])] += 1
    with open(SUMMARY, newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    gates = {}
    with open(GATES, newline="") as f:
        for r in csv.DictReader(f):
            g, d, c = int(r["gate"]), int(r["digit"]), int(r["channel"])
            gates.setdefault(g, {}).setdefault(d, {})[c] = float(r["mean"])
    heat = []
    for g in sorted(gates):
        channels = max(gates[g][0]) + 1
        heat.append([[gates[g][d][c] for c in range(channels)] for d in range(10)])

    tp.apply_style()
    fig = tp.plt.figure(figsize=(15, 7.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.55], height_ratios=[1, 1])
    ax_conf = fig.add_subplot(grid[:, 0])
    ax_gates = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    fig.suptitle("MobileNetV3 from a .tflite file: %d of %d digits give TFLM's exact outputs, %.1f%% accurate, "
                 "%d-byte arena" % (int(summary["digits_matching_tflm"]), len(rows), 100 * summary["accuracy"],
                                    int(summary["arena_bytes"])),
                 fontsize=14, fontweight="bold")

    # 1) confusion matrix of the generated int8 model
    vmax = max(max(r) for r in mat)
    ax_conf.imshow(mat, cmap="Blues")
    ax_conf.set_xticks(range(10))
    ax_conf.set_yticks(range(10))
    ax_conf.set_xlabel("predicted digit (tinymind int8)")
    ax_conf.set_ylabel("actual digit")
    for r in range(10):
        for c in range(10):
            if mat[r][c]:
                ax_conf.text(c, r, str(mat[r][c]), ha="center", va="center", fontsize=8, fontweight="bold",
                             color="white" if mat[r][c] > vmax / 2 else "#222")
    ax_conf.set_title("test confusion (%d of %d outputs differ from TFLM)"
                      % (int(summary["outputs_differing_from_tflm"]), 10 * len(rows)), fontsize=10, color=tp.MUTED)
    ax_conf.grid(False)

    # 2) squeeze-excite gates (0 shuts a channel, 1 passes it): each digit's
    #    mean gate minus that channel's mean over all digits, so what the gate
    #    does differently for each digit stands out
    for ax, h, title in zip(ax_gates, heat, GATE_TITLES):
        channels = len(h[0])
        means = [sum(h[d][c] for d in range(10)) / 10.0 for c in range(channels)]
        dev = [[h[d][c] - means[c] for c in range(channels)] for d in range(10)]
        span = max(abs(v) for row in dev for v in row)
        im = ax.imshow(dev, cmap="RdBu_r", vmin=-span, vmax=span, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(10))
        ax.set_ylabel("actual digit")
        ax.set_xlabel("channel")
        lo, hi = min(min(r) for r in h), max(max(r) for r in h)
        ax.set_title("squeeze-excite %s\nmean gate per digit %.2f to %.2f; shown: minus the channel's mean"
                     % (title, lo, hi), fontsize=10, color=tp.MUTED)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="gate - channel mean")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    tp.finish(fig, tp.png_for(RESULTS))


if __name__ == "__main__":
    main()
