---
title: int8 On-Device Training
parent: Examples
nav_order: 72
layout: default
---

# int8 On-Device Training After an Input Shift

The int8 digits CNN of [`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8) is deployed. Then its input changes: a
"new sensor" blurs each 8x8 digit, lifts its black level to 15% of full scale and cuts its gain to 0.7
(scenario **photometric**), or does all that and also mounts the sensor one pixel off (scenario
**moved**). The device then gets a few labelled digits per class in the new domain and trains the int8
model on them, through the `backward()` the code generator writes for it (`trainable=`, over
`cpp/qtrain.hpp`). Six methods are compared, each training different parameters of the same model:

| Method | Trained | RAM for training |
|---|---|---|
| `head` | the dense layer's weights and biases (head-only fine-tuning) | 2,600 B parameters, 40 B deltas |
| `bias` | the depthwise, pointwise and dense biases | 136 B parameters, 1,536 B deltas |
| `bias_head` | those biases and the dense weights | 2,696 B parameters, 1,536 B deltas |
| `sparse` | the depthwise and pointwise biases, 4 of the 16 pointwise channels, and the dense layer | 2,824 B parameters, 1,536 B deltas |
| `last_two` | every pointwise and dense weight and bias | 2,792 B parameters, 1,064 B deltas |
| `all_bias_head` | every layer's biases, through the residual trunk, and the dense weights | 2,760 B parameters, 6,144 B deltas |

The first five leave the residual trunk (two convolutions, their `Add` and the max pool) frozen; their
arena is 1,024 bytes, as in the inference-only model: the tensors `backward()` reads fit in it.
`all_bias_head` trains through the trunk: the first convolution's output feeds both the second and
the `Add`, so its deltas are the sum of two paths, and the trunk's activations stay live for
`backward()`, which takes the arena to 2,048 bytes. Deltas are float, or q12.20 fixed point in the `_q` models (see below), which use no
floating point at all.

## Protocol

- Shots come from the first 3,000 digits of the UCI training file; the remaining 823 are a validation
  split. Each scenario, method and number of shots (1, 2, 5, 10 per class) gets its learning rate
  from the grid 0.003, 0.01, 0.03, 0.1, 0.3: the rate whose worst result over 10 draws of shots on
  the validation split is best, chosen before the test set is touched. Choosing by the mean instead
  picked a rate for `sparse` (moved, 5 shots) at which 2 of 10 test draws collapsed to 10%: every
  ReLU in the trained block died and no gradient could revive it, and a device has no one to restart
  the run.
- Then each method adapts on 10 draws of shots (data seeds 1 to 10) for 20 epochs of SGD, batch 1,
  softmax cross-entropy on the dequantized logits, and is scored on all 1,797 test digits, shifted and
  original.

## Results

The shipped model scores 97.0% on the original digits, 73.8% after the photometric shift and 19.8%
after the move. Mean and standard deviation over the 10 draws, at 1 and 10 shots per class:

| Scenario | Method | Shifted, 1 shot | Shifted, 10 shots | Original, 10 shots |
|---|---|---|---|---|
| photometric | `head` | 84.9% ± 4.5 | 90.5% ± 2.0 | 93.2% ± 1.4 |
| photometric | `bias` | 87.7% ± 1.9 | **91.7% ± 0.6** | **94.9% ± 0.4** |
| photometric | `bias_head` | 85.2% ± 3.8 | 90.8% ± 1.6 | 93.3% ± 1.0 |
| photometric | `sparse` | 85.3% ± 4.0 | 90.9% ± 0.6 | 93.3% ± 1.0 |
| photometric | `last_two` | 88.6% ± 2.0 | 90.9% ± 0.9 | 92.8% ± 1.2 |
| moved | `head` | 43.4% ± 4.1 | 67.1% ± 7.1 | 42.2% ± 4.0 |
| moved | `bias` | 40.2% ± 3.6 | 51.9% ± 1.9 | **81.6% ± 2.3** |
| moved | `bias_head` | 51.7% ± 4.8 | **77.8% ± 4.8** | 53.1% ± 4.9 |
| moved | `sparse` | 49.6% ± 5.8 | 77.2% ± 3.7 | 52.3% ± 3.4 |
| moved | `last_two` | 53.6% ± 5.0 | 72.0% ± 3.1 | 66.8% ± 6.5 |
| photometric | `all_bias_head` | 84.9% ± 3.6 | 91.6% ± 0.7 | 93.3% ± 1.1 |
| moved | `all_bias_head` | 54.4% ± 3.9 | **79.1% ± 2.6** | 49.5% ± 6.0 |

- **A photometric shift** is an offset and a scale on the input, which the biases absorb: training
  the biases alone recovers the most (91.7% at 10 shots) with the least spread, keeps the most of the
  original domain (94.9%), and needs 136 bytes of trained parameters. Every method recovers to about
  91%; the head alone gets there too but varies most between draws.
- **A moved image** changes which pixels the features see, and the biases cannot undo that: they
  reach 52%. Training the head on top of the biases, or a quarter of the pointwise channels as well
  (the sparse update), reaches 77 to 78%, 10 to 11 points above the head alone. Training both last layers
  whole does worse at 10 shots (72%) but forgets less.
- **Through the residual trunk**, training every bias with the head adds a little: 79.1% against
  77.8% for the moved digits at 10 shots, and the best photometric result at 5 shots (92.0%). It is
  also the least stable: at 5 shots of the moved digits, the rate chosen on validation collapsed 2 of
  the 10 test draws to chance (the other eight reach 73 to 79%). Its six-kilobyte delta scratch does
  not fit the Cortex-M0+'s 8 KB of RAM.
- **Forgetting** follows the adaptation: the methods that move furthest toward the moved domain keep
  about half the original accuracy. An application that must serve both domains keeps the shipped
  parameters and the adapted ones and chooses between them.

![int8 on-device training results]({{ site.baseurl }}/assets/plots/int8_on_device_training.png)

## On the board

`benchmarks/tier1_onboard` (`IMG=train`, one image per method on the L031 with `TRAIN=<method>`)
times one training step on the first test digits, in cycles; the board's trained model matches the
host's bit for bit after a step per digit (built with `-ffp-contract=off` on both sides).

| Method | Cortex-M4 F411 at 100 MHz, -O3: forward / backward | Cortex-M0+ L031 at 32 MHz, -O2: forward / backward | Cortex-M7 H753 at 400 MHz, -O3: forward / backward |
|---|---|---|---|
| `head` | 248,433 / 122,605 (2.5 + 1.2 ms) | 780,148 / 2,559,558 (24.4 + 80.0 ms) | 137,761 / 144,414 (0.34 + 0.36 ms) |
| `bias` | 248,979 / 69,797 (2.5 + 0.7 ms) | 784,106 / 1,654,986 (24.5 + 51.7 ms) | 138,145 / 60,575 (0.35 + 0.15 ms) |
| `bias_head` | 247,723 / 194,226 (2.5 + 1.9 ms) | 781,227 / 4,222,554 (24.4 + 132.0 ms) | 137,675 / 204,106 (0.34 + 0.51 ms) |
| `sparse` | 247,644 / 199,661 (2.5 + 2.0 ms) | 783,209 / 4,364,823 (24.5 + 136.4 ms) | 137,850 / 210,775 (0.34 + 0.53 ms) |
| `last_two` | 247,745 / 192,910 (2.5 + 1.9 ms) | 782,491 / 4,088,069 (24.5 + 127.8 ms) | 137,579 / 187,929 (0.34 + 0.47 ms) |
| `all_bias_head` | 250,940 / 300,397 (2.5 + 3.0 ms) | does not fit | 141,213 / 282,466 (0.35 + 0.71 ms) |

On the F411, `forward()` over the trained parameters in RAM takes 247,644 to 250,940 cycles at -O3,
against 243,584 for the inference-only model in its own image, so keeping them in RAM costs at most
3% (images that hold different code also time differently). On the Cortex-M4 a training step is 1.28
to 1.81 times an inference (2.2 through the residual trunk); on the Cortex-M0+, which has no FPU, the
float deltas run in software and the step is 3.1 to 6.6 times an inference. On the Cortex-M7
the forward pass takes 55% of the M4's cycles but the float `backward()` about as many, so a step is 1.44 to
2.53 times an inference (3.0 through the residual trunk). Ten shots per class for
20 epochs is 2,000 steps: 8.8 s for `bias_head` on the F411 and 1.7 s on the H753. Every L031 image fits its 32 KB of
flash and 8 KB of RAM at `-O2` (not at `-O3`), except `all_bias_head`'s, whose 6 KB of deltas and
2 KB arena do not.

## Fixed-point deltas

`generate.py` also writes each method with `train_value_type="q12.20"` (`model_<method>_q.hpp`,
namespace `adapt::<method>_q`): deltas, scales and the learning rate are `QValue<12, 20>` (products
rounded to nearest), and the target needs no floating point. The example trains every `_q` model on
the same shots at the rate chosen for float. Accuracy at 10 shots per class, float against q12.20,
on the shifted and the original test sets:

| Scenario | `head` | `bias` | `bias_head` | `sparse` | `last_two` | `all_bias_head` |
|---|---|---|---|---|---|---|
| photometric, shifted | 90.5 / 90.3 | 91.7 / 91.6 | 90.8 / 90.7 | 90.9 / 91.1 | 90.9 / 91.1 | 91.6 / 91.3 |
| photometric, original | 93.2 / 93.2 | 94.9 / 95.0 | 93.3 / 93.5 | 93.3 / 93.7 | 92.8 / 92.9 | 93.3 / 93.3 |
| moved, shifted | 67.1 / 68.2 | 51.9 / 52.2 | 77.8 / 76.9 | 77.2 / 78.0 | 72.0 / 71.8 | 79.1 / 79.1 |
| moved, original | 42.2 / 40.4 | 81.6 / 81.5 | 53.1 / 53.1 | 52.3 / 52.0 | 66.8 / 67.4 | 49.5 / 49.7 |

Every pair is within 1.8 points, inside the spread between draws. On the boards (`VALUE=q`), with
every board model matching the host's:

| Method | F411 -O3 backward, float / q12.20 | L031 -O2 backward, float / q12.20 | H753 -O3 backward, float / q12.20 |
|---|---|---|---|
| `head` | 122,605 / 99,092 | 2,559,558 / 781,808 (3.3x) | 144,414 / 75,685 |
| `bias` | 69,797 / 53,529 | 1,654,986 / 400,755 (4.1x) | 60,575 / 30,659 |
| `bias_head` | 194,226 / 158,287 | 4,222,554 / 1,177,623 (3.6x) | 204,106 / 102,238 |
| `sparse` | 199,661 / 164,647 | 4,364,823 / 1,214,238 (3.6x) | 210,775 / 105,137 |
| `last_two` | 192,910 / 140,882 | 4,088,069 / 1,176,918 (3.5x) | 187,929 / 99,207 |
| `all_bias_head` | 300,397 / 246,180 | does not fit | 282,466 / 149,624 |

On the Cortex-M0+ a training step falls from 3.1 to 6.6 inferences to 1.5 to 2.6 (`bias`: 24.5 ms
forward and 12.5 ms backward at 32 MHz), and the images fit its flash at `-O3` as well. On the
Cortex-M4, which has an FPU, fixed point is still 18 to 27% faster, and on the Cortex-M7 it halves
`backward()` (47 to 50% faster).

## Build and run

```bash
make release
make run          # about 2 minutes; writes output/int8_on_device_training*.csv
make plot         # needs matplotlib in a venv
make regenerate   # rebuild the model headers (Python with numpy and onnx, in a venv)
```

`generate.py` writes `weights.hpp` and, per method, `model_<method>.hpp` (namespace
`adapt::<method>`, float deltas) and `model_<method>_q.hpp` (`adapt::<method>_q`, q12.20) from
`../onnx_digits_int8/models/digits_int8.onnx`; the headers are committed.

## Output

- `output/int8_on_device_training.csv`: one row per scenario, method, shots and draw (learning
  rate, shifted and original accuracy, in float and with q12.20 deltas).
- `output/int8_on_device_training_summary.csv`: mean and standard deviation per scenario, method and
  shots, with the no-adaptation baseline.
- `output/int8_on_device_training_memory.csv`: each method's trained-parameter, delta (float and
  q12.20) and arena bytes.

Source: [`examples/int8_on_device_training`](https://github.com/danmcleran/tinymind/tree/master/examples/int8_on_device_training). The library side is on the [on-device fine-tuning page]({{ site.baseurl }}/training/on-device-fine-tuning).
