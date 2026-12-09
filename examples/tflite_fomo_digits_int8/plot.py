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

"""FOMO on digit scenes: twelve test scenes with each digit's box and the
detected centroids, and precision and recall over the score threshold."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

OUT = os.path.join(HERE, "output")
RESULTS = os.path.join(OUT, "tflite_fomo_digits_int8.csv")
SCENES = os.path.join(OUT, "tflite_fomo_digits_int8_scenes.csv")
CURVE = os.path.join(OUT, "tflite_fomo_digits_int8_thresholds.csv")
SHOWN = 12
SIDE = 32


def main():
    with open(SCENES, newline="") as f:
        pixels = {int(r["scene"]): [int(r["p%d" % p]) for p in range(SIDE * SIDE)] for r in csv.DictReader(f)}
    with open(RESULTS, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(CURVE, newline="") as f:
        curve = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.15, 2.4])
    fig.suptitle("FOMO with tinymind: digits found as centroids in 32 x 32 scenes, every output equal to TFLM's",
                 fontsize=14, fontweight="bold")
    for k in range(SHOWN):
        ax = fig.add_subplot(grid[k // 4, k % 4])
        img = [pixels[k][r * SIDE:(r + 1) * SIDE] for r in range(SIDE)]
        ax.imshow(img, cmap="gray", vmin=0, vmax=16, extent=(0, SIDE, SIDE, 0))
        for r in rows:
            if int(r["scene"]) != k:
                continue
            y, x = float(r["y_px"]), float(r["x_px"])
            if r["kind"] == "truth":
                ax.add_patch(tp.plt.Rectangle((x - 4, y - 4), 8, 8, fill=False, edgecolor=tp.MUTED,
                                              linewidth=1.0, linestyle="--"))
            else:
                good = r["matched"] == "1"
                color = tp.PALETTE[2] if good else tp.PALETTE[3]
                ax.plot(x, y, "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
                ax.text(x + 2.2, y - 2.2, r["class"], color=color, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    ax = fig.add_subplot(grid[:, 5])
    ax.plot([c["threshold"] for c in curve], [c["precision"] for c in curve], label="precision",
            color=tp.PALETTE[0])
    ax.plot([c["threshold"] for c in curve], [c["recall"] for c in curve], label="recall", color=tp.PALETTE[1])
    ax.axvline(0.5, color=tp.MUTED, linewidth=1.0, linestyle="--")
    ax.set_xlabel("score threshold (probability)")
    ax.set_ylim(0.9, 1.0)
    ax.set_xlim(0, 1)
    ax.set_title("over all test scenes", fontsize=10, color=tp.MUTED)
    ax.legend(loc="lower left")
    fig.text(0.02, 0.02, "dashed box: a digit; dot: a detection's centroid and class "
             "(green right, red wrong), threshold 0.5", fontsize=9, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    tp.finish(fig, tp.png_for(RESULTS))


if __name__ == "__main__":
    main()
