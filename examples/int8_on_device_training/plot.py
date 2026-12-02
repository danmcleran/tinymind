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

"""int8 on-device training: accuracy on the shifted test set, and on the
original one, against labelled shots per class, for each method and both
scenarios (mean and standard deviation over 10 draws of the shots)."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

SUMMARY = os.path.join(HERE, "output", "int8_on_device_training_summary.csv")
SCENARIOS = [("photometric", "blur, black level, gain"), ("moved", "the same, moved one pixel")]
METHODS = [
    ("none", "no adaptation", tp.PALETTE[7], "--", "x"),
    ("head", "head only", tp.PALETTE[1], "-", "^"),
    ("bias", "biases only", tp.PALETTE[4], "-", "v"),
    ("bias_head", "biases + head", tp.PALETTE[3], "-", "D"),
    ("sparse", "sparse (4/16 channels) + head", tp.PALETTE[2], "-", "o"),
    ("last_two", "last two layers", tp.PALETTE[0], "-", "s"),
    ("all_bias_head", "all biases (through the residual) + head", tp.PALETTE[5], "--", "P"),
]


def main():
    rows = {}
    with open(SUMMARY, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["scenario"], r["method"], int(r["shots"]))] = (
                float(r["shifted_mean"]), float(r["shifted_sd"]), float(r["original_mean"]), float(r["original_sd"]))
    shots = sorted({k[2] for k in rows})

    tp.apply_style()
    fig, axes = tp.plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    fig.suptitle("Training the int8 digits model on the device after its input shifts",
                 fontsize=14, fontweight="bold")
    for col, (scenario, what) in enumerate(SCENARIOS):
        for row, (index, domain) in enumerate(((0, "shifted"), (2, "original"))):
            ax = axes[row][col]
            for key, label, color, style, marker in METHODS:
                ys = [rows[(scenario, key, k)][index] for k in shots]
                sd = [rows[(scenario, key, k)][index + 1] for k in shots]
                ax.plot(shots, ys, color=color, linestyle=style, marker=marker, markersize=6, label=label)
                ax.fill_between(shots, [y - d for y, d in zip(ys, sd)], [y + d for y, d in zip(ys, sd)],
                                color=color, alpha=0.12, linewidth=0)
            ax.set_xscale("log")
            ax.set_xticks(shots)
            ax.set_xticklabels([str(k) for k in shots])
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel(f"accuracy, {domain} test set")
            if row == 1:
                ax.set_xlabel("labelled shots per class")
            ax.set_title(f"{scenario} ({what}): {domain} digits", fontsize=10, color=tp.MUTED)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = tp.png_for(SUMMARY, "")
    fig.savefig(out)
    print("wrote %s" % out)
    if os.environ.get("DISPLAY") and "--no-show" not in sys.argv:
        tp.plt.show()


if __name__ == "__main__":
    main()
