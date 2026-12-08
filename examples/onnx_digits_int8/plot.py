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

"""Generated ONNX model: the activation memory plan, the test confusion, and
how far the int8 and 16x8 models' logits sit from float activations; with the
--drift CSVs present, also accuracy under a simulated sensor drift with and
without test-time adaptation; with the --uncertainty CSVs present, how well
three uncertainty scores flag wrong predictions."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

RESULTS = os.path.join(HERE, "output", "onnx_digits_int8.csv")
PLAN = os.path.join(HERE, "output", "onnx_digits_int8_plan.csv")
SUMMARY = os.path.join(HERE, "output", "onnx_digits_int8_summary.csv")
LOGITS = os.path.join(HERE, "output", "onnx_digits_int8_logits.csv")
DRIFT = os.path.join(HERE, "output", "onnx_digits_int8_drift.csv")
DRIFT_STREAM = os.path.join(HERE, "output", "onnx_digits_int8_drift_stream.csv")
UNCERTAINTY = os.path.join(HERE, "output", "onnx_digits_int8_uncertainty.csv")
UNCERTAINTY_CURVE = os.path.join(HERE, "output", "onnx_digits_int8_uncertainty_curve.csv")
ROLLING = 150
SCORES = (("max_softmax", "max-softmax"), ("margin", "logit margin"), ("temporal", "temporal (TCUQ-style)"))


def plot_uncertainty():
    """AUROC of each score for wrong predictions under three drift
    conditions, and accuracy against the fraction of frames abstained on."""
    with open(UNCERTAINTY, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(UNCERTAINTY_CURVE, newline="") as f:
        curve = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    drifts = (("none", "no drift"), ("fixed", "fixed drift\n(gain 0.6, offset +0.10)"), ("episodes", "drift episodes"))
    cell = {(r["drift"], r["score"]): r for r in rows}

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle("flagging wrong predictions on a simulated camera stream of the optical test digits",
                 fontsize=13, fontweight="bold")
    width = 0.26
    for k, (key, label) in enumerate(SCORES):
        xs = [i + (k - 1) * width for i in range(len(drifts))]
        ys = [float(cell[(d, key)]["auroc_mean"]) for d, _ in drifts]
        es = [float(cell[(d, key)]["auroc_std"]) for d, _ in drifts]
        ax1.bar(xs, ys, width, yerr=es, label=label, color=tp.PALETTE[k], capsize=3, ecolor=tp.FG)
        for x, y in zip(xs, ys):
            ax1.text(x, y + 0.004, "%.3f" % y, ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(range(len(drifts)))
    ax1.set_xticklabels([name for _, name in drifts])
    lo = min(float(r["auroc_mean"]) for r in rows)
    ax1.set_ylim(lo - 0.05, 1.0)
    ax1.set_ylabel("AUROC for a wrong prediction (mean of 5 noise seeds)")
    ax1.set_title("each digit seen for 6 frames with pixel noise; combiner fitted on training digits",
                  fontsize=10, color=tp.MUTED)
    ax1.legend(loc="lower right")

    for k, (key, label) in enumerate(SCORES):
        ax2.plot([100.0 * r["abstain"] for r in curve], [100.0 * r[key] for r in curve], label=label,
                 color=tp.PALETTE[k], linewidth=1.6)
    ax2.set_xlabel("frames abstained on, least certain first (%)")
    ax2.set_ylabel("accuracy on the frames kept (%)")
    ax2.set_title("drift episodes, one noise seed", fontsize=10, color=tp.MUTED)
    ax2.legend(loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    tp.finish(fig, tp.png_for(RESULTS, "_uncertainty"))


def plot_drift():
    """Accuracy over the gain and offset grid, shipped against adapted, and
    rolling accuracy over a stream whose drift grows."""
    with open(DRIFT, newline="") as f:
        grid = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    with open(DRIFT_STREAM, newline="") as f:
        stream = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    gains = sorted({r["gain"] for r in grid}, reverse=True)
    offsets = sorted({r["offset"] for r in grid})
    cell = {(r["gain"], r["offset"]): r for r in grid}

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1))
    fig.suptitle("test-time adaptation on the optical digits under a simulated sensor drift (x read as gain x + offset)",
                 fontsize=13, fontweight="bold")
    lo = min(min(r["shipped"] for r in grid), min(r["adapted_mean"] for r in grid))
    for col, (key, title) in enumerate((("shipped", "forward(): the model as shipped"),
                                        ("adapted_mean", "forwardAdapted(), every frame observed (mean of 10 orders)"))):
        ax = fig.add_subplot(gs[0, col])
        mat = [[cell[(g, o)][key] * 100.0 for o in offsets] for g in gains]
        im = ax.imshow(mat, cmap="viridis", vmin=lo * 100.0, vmax=100.0, aspect="auto")
        for i, g in enumerate(gains):
            for j, o in enumerate(offsets):
                v = mat[i][j]
                ax.text(j, i, "%.1f" % v, ha="center", va="center", fontsize=10,
                        color="black" if v > (lo * 100.0 + 100.0) / 2.0 else "white")
        ax.set_xticks(range(len(offsets)))
        ax.set_xticklabels(["%+.2f" % o for o in offsets])
        ax.set_yticks(range(len(gains)))
        ax.set_yticklabels(["%.1f" % g for g in gains])
        ax.set_xlabel("offset")
        ax.set_ylabel("gain")
        ax.grid(False)
        ax.set_title("%s\naccuracy %%, worst %.1f%%" % (title, min(min(row) for row in mat)),
                     fontsize=10, color=tp.MUTED)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(gs[1, :])
    n = len(stream)

    def rolling(key):
        xs, ys = [], []
        total = 0.0
        for i, r in enumerate(stream):
            total += r[key]
            if i >= ROLLING:
                total -= stream[i - ROLLING][key]
            if i >= ROLLING - 1:
                xs.append(i)
                ys.append(100.0 * total / ROLLING)
        return xs, ys

    for key, label, color in (("shipped", "forward() (shipped)", tp.PALETTE[3]),
                              ("adapted", "forwardAdapted(), every frame observed", tp.PALETTE[0]),
                              ("quarter", "forwardAdapted(), one frame in four observed", tp.PALETTE[2])):
        xs, ys = rolling(key)
        total = sum(r[key] for r in stream) / n
        ax.plot(xs, ys, label="%s: %.1f%% overall" % (label, 100.0 * total), color=color,
                linewidth=1.6 if key != "quarter" else 1.2, linestyle="-" if key != "quarter" else "--")
    ax.set_xlim(0, n - 1)
    ax.set_xlabel("test digit (stream position); the gain falls from %.1f to %.1f and the offset from %.2f to %.2f"
                  % (stream[0]["gain"], stream[-1]["gain"], stream[0]["offset"], stream[-1]["offset"]))
    ax.set_ylabel("accuracy over the last %d digits (%%)" % ROLLING)
    ax.set_title("a drift that grows over the stream", fontsize=10, color=tp.MUTED)
    ax.legend(loc="lower left")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, tp.png_for(RESULTS, "_drift"))


def main():
    with open(PLAN, newline="") as f:
        plan = [dict(r) for r in csv.DictReader(f)]
    for r in plan:
        for k in ("offset", "size", "first_layer", "last_layer"):
            r[k] = int(r[k])
    with open(RESULTS, newline="") as f:
        rows = list(csv.DictReader(f))
    mat = [[0] * 10 for _ in range(10)]
    for r in rows:
        mat[int(r["label"])][int(r["tinymind"])] += 1
    acc = sum(mat[i][i] for i in range(10)) / len(rows)
    agree = sum(r["tinymind"] == r["onnxruntime"] for r in rows)

    with open(SUMMARY, newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    arena, unshared, layers = (int(summary[k]) for k in ("arena_bytes", "unshared_bytes", "layers"))
    with open(LOGITS, newline="") as f:
        logits = list(csv.DictReader(f))

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.15, 1])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, :])
    fig.suptitle("Generated CNN from ONNX: one planned arena, 97% on optical digits, int8 or 16x8 activations",
                 fontsize=14, fontweight="bold")

    # 1) memory plan: each buffer is a box spanning the layers it is live for,
    #    at the arena bytes it occupies.
    for i, r in enumerate(sorted(plan, key=lambda r: r["first_layer"])):
        x0 = r["first_layer"] - 0.42
        width = r["last_layer"] - r["first_layer"] + 0.84
        color = tp.PALETTE[i % len(tp.PALETTE)]
        ax1.add_patch(tp.plt.Rectangle((x0, r["offset"]), width, r["size"], facecolor=color,
                                       edgecolor=tp.BG, linewidth=1.2, alpha=0.9))
        ax1.text(x0 + width / 2, r["offset"] + r["size"] / 2,
                 "%s\n%d B" % (r["outputs"].replace(" + ", " then "), r["size"]),
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax1.axhline(arena, color=tp.FG, linewidth=1.0, linestyle="--")
    ax1.text(layers - 0.45, arena, "arena %d B; one buffer per output would need %d B" % (arena, unshared),
             ha="right", va="bottom", fontsize=9, color=tp.FG)
    ax1.set_xlim(-0.6, layers - 0.4)
    ax1.set_ylim(0, arena * 1.12)
    ax1.set_xticks(range(layers))
    ax1.set_xlabel("layer (graph order); a box spans the layers its output is live for")
    ax1.set_ylabel("arena offset (bytes)")
    ax1.set_title("activation memory plan", fontsize=10, color=tp.MUTED)
    ax1.grid(axis="x", visible=False)

    # 2) confusion matrix of the generated int8 model
    im = ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xlabel("predicted digit (tinymind int8)")
    ax2.set_ylabel("actual digit")
    vmax = max(max(r) for r in mat)
    for r in range(10):
        for c in range(10):
            if mat[r][c]:
                ax2.text(c, r, str(mat[r][c]), ha="center", va="center", fontsize=8, fontweight="bold",
                         color="white" if mat[r][c] > vmax / 2 else "#222")
    ax2.set_title("test confusion (acc %.3f; same class as ONNX Runtime on %d of %d)"
                  % (acc, agree, len(rows)), fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # 3) logit error against the same int8 weights run with float activations
    import numpy as np
    bins = np.logspace(-6, 0.5, 66)
    for key, label, color in (("int8", "int8 activations", tp.PALETTE[3]),
                              ("int16x8", "int16 activations (16x8)", tp.PALETTE[0])):
        err = np.array([abs(float(r[key]) - float(r["reference"])) for r in logits])
        ax3.hist(np.maximum(err, 1.1e-6), bins=bins, color=color, alpha=0.75,
                 label="%s: mean %.4f, max %.4f" % (label, err.mean(), err.max()))
    ax3.set_xscale("log")
    ax3.set_xlabel("|logit - logit with float activations| (same int8 weights; logits span about %.0f)"
                   % (max(float(r["reference"]) for r in logits) - min(float(r["reference"]) for r in logits)))
    ax3.set_ylabel("logits (%d digits x 10)" % (len(logits) // 10))
    ax3.set_title("activation precision: the 16x8 model's logits are %.0fx closer on average, for %.0f B of arena "
                  "instead of %d\n16x8 accuracy %.4f; same class as the float model on %d of %d digits (int8: %d)"
                  % (summary["mean_logit_error_int8"] / summary["mean_logit_error_16x8"],
                     summary["arena_bytes_16x8"], arena, summary["accuracy_16x8"],
                     summary["same_class_as_float_16x8"], len(rows), summary["same_class_as_float_int8"]),
                  fontsize=10, color=tp.MUTED)
    ax3.legend(loc="upper left")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, tp.png_for(RESULTS))
    if os.path.exists(DRIFT) and os.path.exists(DRIFT_STREAM):
        plot_drift()
    if os.path.exists(UNCERTAINTY) and os.path.exists(UNCERTAINTY_CURVE):
        plot_uncertainty()


if __name__ == "__main__":
    main()
