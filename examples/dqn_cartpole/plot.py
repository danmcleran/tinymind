#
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
#


"""DQN cart-pole: the progress of training, and one balanced episode."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plotting"))
import tinymind_plot as tp  # noqa: E402

TRAINING = os.path.join(HERE, "output", "dqn_cartpole_training.csv")
TEST = os.path.join(HERE, "output", "dqn_cartpole_test.csv")


def main():
    training, _ = tp.read_csv(TRAINING)
    test, _ = tp.read_csv(TEST)
    seconds = [step * 0.02 for step in test["step"]]

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Balancing a pole with DeepQLearner (Q16.16, 4-24-2)",
                 fontsize=14, fontweight="bold")

    tp.line(ax1, training["step"], {"mean of 20 episodes": training["mean_steps_balanced"]},
            xlabel="training steps", ylabel="steps until the pole falls (500 at most)")
    ax1.set_ylim(0, 525)
    ax1.set_title("controller tried out during training", fontsize=10, color=tp.MUTED)

    tp.line(ax2, seconds, {"pole angle": test["angle_degrees"]},
            xlabel="seconds", ylabel="degrees (an episode ends at 12)")
    ax2.set_ylim(-12, 12)
    ax2.set_title("one episode of the best controller", fontsize=10, color=tp.MUTED)

    tp.line(ax3, seconds, {"cart position": test["position_m"]},
            xlabel="seconds", ylabel="m (the track ends at 2.4)")
    ax3.set_ylim(-2.4, 2.4)
    ax3.set_title("the same episode", fontsize=10, color=tp.MUTED)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, tp.png_for(TRAINING))


if __name__ == "__main__":
    main()
