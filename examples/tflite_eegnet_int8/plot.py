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

"""EEGNet on motor imagery EEG: the accuracy of every fold in float and in int8,
which classes the int8 model confuses, and the memory the two layer orders
need."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

FOLDS = os.path.join(HERE, "cross_validation.csv")
SUMMARY = os.path.join(HERE, "output", "tflite_eegnet_int8_summary.csv")
CLASSES = ["left_fist", "right_fist", "rest", "feet"]


def main():
    with open(FOLDS, newline="") as f:
        folds = list(csv.DictReader(f))
    with open(SUMMARY, newline="") as f:
        summary = {r["metric"]: int(r["value"]) for r in csv.DictReader(f)}

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    fig.suptitle("EEGNet with ELU, int8: imagined movement from 2 seconds of EEG, every output equal to TFLM's",
                 fontsize=14, fontweight="bold")

    # 1) accuracy per fold, on people the network was not trained on
    kinds = [("float", "float32", 1), ("int8_published", "int8, published order", 3),
             ("int8_swapped", "int8, electrodes first", 0)]
    for k, (column, label, color) in enumerate(kinds):
        values = [100 * float(r[column]) for r in folds]
        mean = sum(values) / len(values)
        x = [i + 0.27 * (k - 1) for i in range(len(values) + 1)]
        ax1.bar(x, values + [mean], width=0.25, color=tp.PALETTE[color], label=label)
        ax1.text(x[-1], mean + 0.8, "%.1f" % mean, ha="center", fontsize=7, color=tp.FG)
    ax1.axvline(len(folds) - 0.5, ymax=0.78, color=tp.MUTED, linewidth=0.8, linestyle=":")
    ax1.axhline(25, color=tp.FG, linewidth=0.8, linestyle="--")
    ax1.text(-0.42, 26, "chance", fontsize=8, color=tp.FG)
    ax1.set_xticks(range(len(folds) + 1), ["fold %s" % r["fold"] for r in folds] + ["mean"])
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("accuracy, 4 classes (%)")
    ax1.set_title("each fold: 21 people not seen in training", fontsize=10, color=tp.MUTED)
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(axis="x", visible=False)

    # 2) the int8 electrodes-first model's confusion, over every fold
    counts = [[sum(int(r["%s_as_%s" % (a, b)]) for r in folds) for b in CLASSES] for a in CLASSES]
    share = [[100.0 * v / sum(row) for v in row] for row in counts]
    ax2.imshow(share, cmap="Blues", vmin=0, vmax=100)
    names = [c.replace("_", " ") for c in CLASSES]
    ax2.set_xticks(range(4), names, rotation=30)
    ax2.set_yticks(range(4), names)
    ax2.set_xlabel("predicted")
    ax2.set_ylabel("imagined")
    ax2.grid(False)
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, "%.0f%%" % share[i][j], ha="center", va="center", fontsize=11,
                     color="white" if share[i][j] > 50 else "black")
    ax2.set_title("int8, electrodes first, all folds", fontsize=10, color=tp.MUTED)

    # 3) RAM
    arenas = [summary["published_arena_bytes"], summary["swapped_arena_bytes"]]
    labels = ["published\norder", "electrodes\nfirst"]
    given = summary["input_bytes"]
    ax3.bar(labels, [given, given], color=tp.PALETTE[1], label="input (one trial)")
    ax3.bar(labels, arenas, bottom=[given, given], color=tp.PALETTE[0], label="arena (scratch)")
    for x, arena in enumerate(arenas):
        ax3.text(x, given + arena, "{:,} B".format(given + arena), ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=tp.FG)
    ax3.set_ylim(0, 1.25 * (given + arenas[0]))
    ax3.set_ylabel("RAM (bytes)")
    ax3.set_title("same network, two layer orders", fontsize=10, color=tp.MUTED)
    ax3.legend(fontsize=9, loc="upper right")
    ax3.grid(axis="x", visible=False)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, tp.png_for(SUMMARY))


if __name__ == "__main__":
    main()
