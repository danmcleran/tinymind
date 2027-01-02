---
title: Human Activity Recognition (LSTM)
parent: Examples
nav_order: 54
layout: default
---

# Human Activity Recognition (LSTM)

A recurrent human-activity classifier over tri-axial accelerometer sequences, inspired by the UCI [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240) dataset. It discriminates WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, and SITTING, and the synthetic task is built so that the stairs classes can only be told apart by the order of the samples.

## How it works

- Q16.16 fixed-point **LSTM**, 3 inputs &rarr; one hidden LSTM layer of 16 tanh neurons &rarr; 4 sigmoid outputs, with `GradientClipByValue`, learning rate 0.15 and no momentum (the library default of 0.25 with momentum 0.5 oscillates on this task in Q16.16).
- Each window is 32 timesteps. The cell state is reset (`resetState()`) at the start of every window; all 32 steps are supervised toward the window label, trained on every step, and the prediction is read at the final timestep as the argmax of the output logits (`getPredictedClass()`). 60 epochs of shuffled passes.
- The three walking classes share the step rate, lateral sway, gravity direction, and the per-axis mean and standard deviation. Level walking has a sinusoidal vertical acceleration; the stairs classes have a sawtooth, and WALKING_DOWNSTAIRS is WALKING_UPSTAIRS played backwards in time, so every individual sample has the same distribution in both. An LSTM that reads one timestep at a time can only separate them by remembering earlier samples.

## Build and run

```bash
cd examples/har_activity
make release
make run
make plot      # needs matplotlib; a venv/pyenv works if it is not already in your Python
./output/har_activity --readout-only   # ablation: train only the hidden-to-output weights
```

By default the example synthesizes the accelerometer windows (deterministic, seed 7; 200 windows/class train, 50/class test, generated independently). To use real data, drop a long-format `har.csv` (`window,t,ax,ay,az,label`, contiguous rows per window) into `./output/` and it is loaded instead, with an 80/20 deterministic split.

## Results

| Model | Test accuracy |
|---|---|
| LSTM, all weights trained | **100%** (200/200); 87.0% mean over 10 seeds |
| LSTM, `--readout-only` (input, gate and recurrent weights frozen at their random initial values) | 50.0% |
| Nearest centroid on per-axis mean + standard deviation (ignores sample order) | 52.5% |
| Chance | 25% |

The two order-blind baselines both separate SITTING and lose most of the walking classes. Training the LSTM's gates and recurrent weights is what reads the sample order: it lifts accuracy from 50% to 100% on the default seed. Recurrent training is noisy on this task, though: over data seeds 1 to 10 (weights from seed 1) the full model scores 87.0% ± 20.1%. Eight of the ten seeds reach 84.5% to 100%, and two are still at 50%, where `--readout-only` stays on every seed. That is the task and not the number format: over 24 seeds the same network in `double` averages 86.7% at a learning rate of 0.1 and 93.0% at 0.15, and Q16.16 averages 77.2% and 86.7%. The rate was 0.1 while the arithmetic still rounded down.

## Output

![HAR training loss, 4x4 test confusion matrix, and per-activity accelerometer traces]({{ site.baseurl }}/assets/plots/har_activity.png)

The right panel shows one window of each class. The stairs traces are mirror images in time on the vertical (dotted) axis; the confusion matrix shows all four classes separated on the default seed.

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/har_activity)
