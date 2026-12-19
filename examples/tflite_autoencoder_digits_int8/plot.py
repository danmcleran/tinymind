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

"""Autoencoder anomaly detection: images and their reconstructions, the score
distributions with the alarm threshold, and the AUROC of each detector."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

OUT = os.path.join(HERE, "output")
NAME = "tflite_autoencoder_digits_int8"
RESULTS = os.path.join(OUT, NAME + ".csv")
SETS = ["normal digit", "unseen digit", "lost columns", "inverted patch", "pixel noise"]
DETECTORS = ["autoencoder", "full Gaussian", "diagonal Gaussian"]
SHOWN = 3


def rows(name):
    with open(os.path.join(OUT, name), newline="") as f:
        return list(csv.DictReader(f))


def main():
    images = {(r["set"], int(r["image"]), r["kind"]): r for r in rows(NAME + "_images.csv")}
    scores = rows(NAME + "_scores.csv")
    summary = {(r["detector"], r["set"]): float(r["auroc"]) for r in rows(NAME + ".csv")}
    stream = rows(NAME + "_stream.csv")

    tp.apply_style()
    fig = tp.plt.figure(figsize=(15, 8.6))
    fig.suptitle("Int8 autoencoder trained on digits 0 to 4: what it cannot copy is an anomaly",
                 fontsize=14, fontweight="bold")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], left=0.07, right=0.98, top=0.88, bottom=0.08, wspace=0.16)
    grid = outer[0].subgridspec(len(SETS), 2 * SHOWN, wspace=0.08, hspace=0.32)
    for s, name in enumerate(SETS):
        for k in range(SHOWN):
            for half, kind in enumerate(("input", "output")):
                r = images[(name, k, kind)]
                ax = fig.add_subplot(grid[s, 2 * k + half])
                ax.imshow([[float(r["p%d" % (8 * y + x)]) for x in range(8)] for y in range(8)],
                          cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if s == 0:
                    ax.set_title(kind, fontsize=9, color=tp.MUTED)
                if half == 1:
                    ax.set_xlabel("error %.0f" % float(r["score_steps"]), fontsize=9)
                if k == 0 and half == 0:
                    ax.set_ylabel(name, fontsize=10)

    right = outer[1].subgridspec(3, 1, height_ratios=[1.15, 1.0, 0.8], hspace=0.62)
    ax = fig.add_subplot(right[0])
    edges = [2 * i for i in range(61)]
    for s, name in enumerate(SETS):
        values = [min(float(r["score_steps"]), 119.9) for r in scores if r["set"] == name]
        ax.hist(values, bins=edges, histtype="step", linewidth=1.8, color=tp.PALETTE[[2, 3, 1, 4, 0][s]], label=name)
    threshold = float(stream[0]["threshold_steps"])
    ax.set_ylim(0, 1.18 * ax.get_ylim()[1])
    ax.axvline(threshold, color=tp.FG, linestyle="--", linewidth=1.2)
    ax.annotate("alarm above %.1f" % threshold, (threshold, 0.93 * ax.get_ylim()[1]), xytext=(-5, 0),
                textcoords="offset points", ha="right", fontsize=9, color=tp.FG)
    ax.set_xlim(0, 120)
    ax.set_xlabel("reconstruction error (int8 output steps)")
    ax.set_ylabel("images")
    ax.legend(fontsize=8, loc="upper right")

    ax = fig.add_subplot(right[1])
    width = 0.26
    for d, name in enumerate(DETECTORS):
        xs = [i + (d - 1) * width for i in range(4)]
        ys = [summary[(name, s)] for s in SETS[1:]]
        ax.bar(xs, ys, width=width * 0.92, color=tp.PALETTE[[2, 0, 7][d]], label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.008, "%.2f" % y, ha="center", fontsize=8, color=tp.FG)
    ax.set_xticks(range(4))
    ax.set_xticklabels(SETS[1:])
    ax.set_ylim(0.5, 1.06)
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)

    ax = fig.add_subplot(right[2])
    ax.axvspan(200, 400, color=tp.PALETTE[3], alpha=0.15, linewidth=0)
    ax.plot([int(r["frame"]) for r in stream], [100 * float(r["rate"]) for r in stream], color=tp.PALETTE[2])
    ax.text(300, 8, "unseen digits", ha="center", fontsize=9, color=tp.FG)
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 100)
    ax.set_xlabel("frame of a stream")
    ax.set_ylabel("alarm rate (%)")
    tp.finish(fig, tp.png_for(RESULTS))


if __name__ == "__main__":
    main()
