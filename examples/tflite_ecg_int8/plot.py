#!/usr/bin/env python3
# Copyright (c) 2027 Dan McLeran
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

"""Heartbeats in three classes, int8: what the network sees of a ventricular
beat, how cross-validation on the training people compares with the results on
new people, and how the committed int8 model names the test beats."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

OUT = os.path.join(HERE, "output", "tflite_ecg_int8")
CLASSES = ("N", "S", "V")
NAMES = ("normal (N)", "early, from above (S)", "ventricular (V)")
RATE = 120.0        # samples per second
BEFORE = 40         # samples before the beat
# Int8 steps to millivolts: the input's scale is 2 / 255, and 1 is 3 mV.
MILLIVOLTS = 2.0 / 255 * 3.0


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def found_and_right(table, keep):
    """Per class: the share found and the share of its alarms that is right."""
    counts = [[sum(int(r["%s_as_%s" % (a, b)]) for r in table if keep(r)) for b in CLASSES] for a in CLASSES]
    found = [100.0 * counts[k][k] / sum(counts[k]) for k in range(3)]
    right = [100.0 * counts[k][k] / sum(counts[a][k] for a in range(3)) for k in range(3)]
    return found, right, counts


def main():
    beats = rows(OUT + ".csv")
    signals = rows(OUT + "_signals.csv")
    validation = rows(os.path.join(HERE, "cross_validation.csv"))
    test = rows(os.path.join(HERE, "test_results.csv"))

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.15, 1.35, 1]})
    fig.suptitle("Heartbeats in three classes, int8: ventricular beats are found in new people, early beats are not",
                 fontsize=14, fontweight="bold")

    # 1) the first ventricular beat the model recognizes, and the usual beat
    beat = next(r for r in beats if r["true_class"] == "V" and r["named_class"] == "V")
    mine = [r for r in signals if r["beat"] == beat["beat"]]
    t = [1000.0 * (int(r["sample"]) - BEFORE) / RATE for r in mine]
    signal = [MILLIVOLTS * int(r["signal_q"]) for r in mine]
    usual = [MILLIVOLTS * (int(r["signal_q"]) - int(r["less_usual_q"])) for r in mine]
    ax1.plot(t, usual, color=tp.PALETTE[0], label="usual beat (running average)")
    ax1.plot(t, signal, color=tp.PALETTE[1], label="this beat (V)")
    ax1.fill_between(t, usual, signal, color=tp.PALETTE[1], alpha=0.18, label="difference, the network's input")
    ax1.set_ylim(min(signal + usual) - 0.2, max(signal + usual) + 1.1)
    ax1.set_xlabel("time around the beat (ms)")
    ax1.set_ylabel("millivolts")
    ax1.set_title("recording %s" % beat["recording"], fontsize=10, color=tp.MUTED)
    ax1.legend(fontsize=9, loc="upper left")

    # 2) cross-validation on the training people against the test people, all seeds
    near = found_and_right(validation, lambda r: r["network"] == "chosen")
    new = found_and_right(test, lambda r: r["kind"] == "float")
    for k, (values, color, label) in enumerate([
            (near[0], tp.PALETTE[0], "found, cross-validation"), (new[0], tp.PALETTE[1], "found, 22 test people"),
            (near[1], tp.PALETTE[0], "alarms right, cross-validation"),
            (new[1], tp.PALETTE[1], "alarms right, 22 test people")]):
        x = [i + 0.2 * (k - 1.5) for i in range(3)]
        ax2.bar(x, values, width=0.18, color=color, alpha=1.0 if k < 2 else 0.5, label=label)
        for a, v in zip(x, values):
            ax2.text(a, v + 1, "%.0f" % v, ha="center", fontsize=8, color=tp.FG)
    ax2.set_xticks(range(3), NAMES)
    ax2.set_ylim(0, 135)
    ax2.set_yticks(range(0, 101, 20))
    ax2.set_ylabel("percent of beats")
    ax2.set_title("float, five trainings each", fontsize=10, color=tp.MUTED)
    ax2.legend(fontsize=8.5, loc="upper center", ncols=2)
    ax2.grid(axis="x", visible=False)

    # 3) the committed int8 model on every test beat
    counts = found_and_right(test, lambda r: r["kind"] == "int8")[2]
    share = [[100.0 * v / sum(row) for v in row] for row in counts]
    ax3.imshow(share, cmap="Blues", vmin=0, vmax=100)
    ax3.set_xticks(range(3), CLASSES)
    ax3.set_yticks(range(3), CLASSES)
    ax3.set_xlabel("named")
    ax3.set_ylabel("true class")
    ax3.grid(False)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, "{:.1f}%\n{:,}".format(share[i][j], counts[i][j]), ha="center", va="center", fontsize=11,
                     color="white" if share[i][j] > 50 else "black")
    ax3.set_title("committed int8 model, {:,} test beats".format(sum(map(sum, counts))), fontsize=10, color=tp.MUTED)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, tp.png_for(OUT + ".csv"))


if __name__ == "__main__":
    main()
