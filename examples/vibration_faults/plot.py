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

"""Vibration fault classification: predictions over one test machine's run,
recall by fault severity, and balanced accuracy with and without the
machine's baseline."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

FRAMES = os.path.join(HERE, "output", "vibration_faults.csv")
SUMMARY = os.path.join(HERE, "output", "vibration_faults_summary.csv")
SETS = [("logmel32", "log-mel, 32 bands"),
        ("logmel8", "log-mel, 8 bands"),
        ("bands", "QBandEnergies, 8 bands + centroid"),
        ("stats", "QTimeStats, 4 statistics"),
        ("bands+stats", "bands + statistics")]
CONDITIONS = ["normal", "bearing", "imbalance", "looseness"]
FAULTS = CONDITIONS[1:]


def condition_color(name):
    return tp.MUTED if name == "normal" else tp.PALETTE[FAULTS.index(name) + 4]


def spans(values, times):
    """(value, start, end) for each run of equal values."""
    out = []
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((values[start], times[start], times[i - 1] + 0.04))
            start = i
    return out


def main():
    with open(FRAMES, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(SUMMARY, newline="") as f:
        summary = list(csv.DictReader(f))
    fleets = len({r["fleet"] for r in summary} - {"mean", "worst"})
    machine = rows[0]["machine"]
    run = [r for r in rows if r["machine"] == machine]
    t0 = float(run[0]["time_s"])
    t = [float(r["time_s"]) - t0 for r in run]

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 9.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    fig.suptitle("Vibration fault classification on machines it was not trained on",
                 fontsize=14, fontweight="bold")

    # 1) The truth and each set's prediction over one test machine's run,
    # with the machine's baseline subtracted.
    ax = fig.add_subplot(grid[0, :])
    lanes = [("true condition", [r["condition"] for r in run])]
    for key, label in SETS:
        lanes.append((label, [r[key + "_baseline"] for r in run]))
    for lane, (label, values) in enumerate(lanes):
        y = len(lanes) - 1 - lane
        for name, a, b in spans(values, t):
            ax.broken_barh([(a, b - a)], (y - 0.38, 0.76), facecolors=condition_color(name), linewidth=0)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([label for label, _ in reversed(lanes)])
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("test time (s); each fault grows from nothing to full severity over its 60 s")
    ax.set_title("test machine %s, features less its baseline: the condition each frame was given" % machine,
                 fontsize=10, color=tp.MUTED)
    handles = [tp.plt.Rectangle((0, 0), 1, 1, color=condition_color(c)) for c in CONDITIONS]
    ax.legend(handles, CONDITIONS, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9)

    # 2) Recall on the faults by severity, averaged over the three faults.
    ax = fig.add_subplot(grid[1, 0])
    centres = [12.5, 37.5, 62.5, 87.5]
    for i, (key, label) in enumerate(SETS):
        recall = []
        for b in range(4):
            values = [float(r["recall"]) for r in summary
                      if r["fleet"] == "mean" and r["mode"] == "baseline" and r["set"] == key
                      and r["condition"] in FAULTS and r["severity_bin"] == str(b)]
            recall.append(100.0 * sum(values) / len(values))
        ax.plot(centres, recall, color=tp.PALETTE[i], marker="o", linewidth=1.6, label=label)
    ax.set_xticks(centres)
    ax.set_xticklabels(["0-25%", "25-50%", "50-75%", "75-100%"])
    ax.set_xlabel("fault severity")
    ax.set_ylabel("fault frames classified correctly (%)")
    ax.set_ylim(0, 105)
    ax.set_title("recall on the three faults by severity, with the baseline (mean of %d fleets)" % fleets,
                 fontsize=10, color=tp.MUTED)
    ax.legend(fontsize=8, loc="lower right")

    # 3) Balanced accuracy with and without the machine's baseline.
    ax = fig.add_subplot(grid[1, 1])
    width = 0.38
    for m, (mode, label) in enumerate((("absolute", "features as computed"),
                                       ("baseline", "less the machine's baseline"))):
        values = []
        worst = []
        for key, _ in SETS:
            pick = [r for r in summary if r["mode"] == mode and r["set"] == key and r["condition"] == "balanced"]
            values.append(100.0 * float(next(r for r in pick if r["fleet"] == "mean")["recall"]))
            worst.append(100.0 * float(next(r for r in pick if r["fleet"] == "worst")["recall"]))
        xs = [x + (m - 0.5) * width for x in range(len(SETS))]
        ax.bar(xs, values, width, color=tp.PALETTE[m * 2], alpha=0.55 if m == 0 else 1.0, label=label)
        # The worst fleet, as a tick below the mean.
        ax.errorbar(xs, values, yerr=[[v - w for v, w in zip(values, worst)], [0] * len(values)], fmt="none",
                    ecolor=tp.FG, elinewidth=1.0, capsize=3)
        for x, v in zip(xs, values):
            ax.text(x, v + 1, "%.0f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([key for key, _ in SETS], fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title("balanced accuracy, mean of %d fleets (whisker: worst fleet)" % fleets, fontsize=10,
                 color=tp.MUTED)
    ax.legend(fontsize=8, loc="upper center", ncol=2)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, tp.png_for(FRAMES))


if __name__ == "__main__":
    main()
