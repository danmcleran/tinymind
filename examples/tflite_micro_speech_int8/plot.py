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

"""micro_speech on tinymind: the front end's int8 features for TFLite
Micro's four recordings, and the keyword model's scores along a five-second
stream of all four. Every value equals TFLM's."""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

FEATURES = os.path.join(HERE, "output", "tflite_micro_speech_int8_features.csv")
STREAM = os.path.join(HERE, "output", "tflite_micro_speech_int8_stream.csv")
RECORDINGS = ("yes", "no", "silence", "noise")
CLASSES = ("silence", "unknown", "yes", "no")
SEGMENTS = ("silence", "yes", "noise", "no", "silence")


def main():
    with open(FEATURES, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(STREAM, newline="") as f:
        stream = list(csv.DictReader(f))

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 8.2))
    grid = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], width_ratios=[1, 1, 1, 1, 0.05])
    fig.suptitle("micro_speech on tinymind: TFLite Micro's front end and keyword model, every value bit-exact",
                 fontsize=14, fontweight="bold")

    for k, name in enumerate(RECORDINGS):
        ax = fig.add_subplot(grid[0, k])
        mat = [[int(r["f%d" % c]) for r in rows if r["recording"] == name] for c in range(40)]
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="magma", vmin=-128, vmax=127)
        ax.set_title('"%s" (1 s, 49 frames)' % name, fontsize=11)
        ax.set_xlabel("frame (20 ms)")
        if k == 0:
            ax.set_ylabel("mel channel")
        ax.grid(False)
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 4]), label="int8 feature")

    ax = fig.add_subplot(grid[1, :4])
    t = [float(r["end_s"]) for r in stream]
    for k, seg in enumerate(SEGMENTS):
        ax.axvspan(k, k + 1, color=tp.GRID, alpha=0.35 if k % 2 == 0 else 0.15, linewidth=0)
        ax.text(k + 0.5, 1.02, seg, ha="center", va="bottom", fontsize=10, color=tp.MUTED,
                transform=ax.get_xaxis_transform())
    for c, name in enumerate(CLASSES):
        ax.plot(t, [int(r[name]) / 256.0 for r in stream], label=name, color=tp.PALETTE[c])
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("time at the end of the scored second (s)")
    ax.set_ylabel("score (softmax)")
    ax.set_title("one front end over a 5 s stream, the model on the last second every 40 ms (%d windows)"
                 % len(stream), fontsize=10, color=tp.MUTED, pad=22)
    ax.legend(loc="center left", bbox_to_anchor=(1.005, 0.5))

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, tp.png_for(FEATURES).replace("_features", ""))


if __name__ == "__main__":
    main()
