# tflite_eegnet_int8

EEGNet, a small convolutional network for EEG signals, reads 2 seconds of
brain activity from 38 electrodes and says which of four things the person was
doing: imagining moving the left fist, the right fist or both feet, or resting.
It is trained in Keras on recordings of 84 people, tested on 21 others,
converted to int8 by `TFLiteConverter`, and run by C++ that
`apps/import_tflite` generated.

It shows two things:

  * **ELU, the activation EEG networks use, as an int8 table.**
    `TFLiteConverter` leaves an ELU in float, so TensorFlow Lite for
    Microcontrollers (TFLM) runs three operators for each one. The importer
    replaces them with one 256-byte table that gives the same int8 values.
  * **The same network in a fifth of the memory.** EEGNet filters every
    electrode in time first and combines the electrodes afterwards. Both steps
    are linear, so they can trade places after training. The model then needs
    7,490 bytes for its input and scratch memory, not 38,306.

`tflite_eegnet_int8.cpp` runs both forms on 20 test trials and fails unless
every output equals TFLM's.

This is a benchmark task from the research literature, not a usable brain
computer interface: about one answer in three is wrong. It is not a medical
device.

## Results

Accuracy on people the network was not trained on. Each fold trains on 84
people and tests on the other 21 (1,764 trials). Guessing gives 25%.

| Fold | float | int8, published order | int8, electrodes first |
|---|---:|---:|---:|
| 0 | 67.2% | 67.7% | 67.9% |
| 1 | 65.5% | 65.1% | 65.7% |
| 2 | 68.4% | 67.4% | 68.1% |
| 3 | 59.1% | 58.8% | 59.4% |
| 4 (the committed model) | 61.7% | 60.8% | 60.9% |
| **mean** | **64.4%** | **63.9%** | **64.4%** |

Wang et al. (2020) report 64.76% for the network of the same size, so the
training here reproduces theirs. The committed model is the last fold's, not
the best one's.

| | published order | electrodes first |
|---|---:|---:|
| input (one trial) | 4,066 B | 4,066 B |
| scratch arena | 34,240 B | 3,424 B |
| weights | 1,720 B | 2,064 B |
| time on a Cortex-M4 at 100 MHz (NUCLEO-F411RE, `-O3`, SMLAD) | 83.5 ms | 16.3 ms |
| TFLM with CMSIS-NN on the same board | 236.9 ms | 22.5 ms |

All 14,112 outputs over fold 4's 1,764 test trials (`make test-set`) equal
TFLM's.

The board figures come from
[`benchmarks/framework_comparison_f411`](../../benchmarks/framework_comparison_f411/README.md#eegnet-motor-imagery-eeg-f411)
(`make SUITE=eeg`), which also lists the time of every layer.

## Combining the electrodes first

The published network begins with 8 temporal filters of 43 samples, applied to
each of the 38 electrodes, then a batch normalization, then a depthwise
convolution over the electrodes that makes 2 outputs from each filter's 38
signals:

`Conv 43x1 (8)` -> batch norm -> `depthwise 1x38 (x2)` -> batch norm -> ELU ->
...

The first layer's output is 107 samples x 38 electrodes x 8 filters, 32,528
bytes. Nothing between the input and the ELU is nonlinear, though, so the
order does not matter: `spatial_first()` in `train.py` combines the electrodes
into 16 signals first and filters those in time, folding both batch
normalizations into the weights and biases:

`Conv 1x1 (38 -> 16)` -> `depthwise 43x1 (16)` -> ELU -> ...

The largest layer output is now 107 x 16, 1,712 bytes, and each temporal
filter runs once on each of 16 signals and not on 38. In float the two give
the same probabilities to within 7e-7. In int8 they round differently, so they
are two models, each compared with TFLM running the same `.tflite` file; they
differ in accuracy by at most 0.8 points in a fold.

This is a rewrite of the trained model in Python, before conversion. The
importer does not do it: it reproduces the `.tflite` file it is given.

After the ELU both continue with `average pool 3x1` -> `depthwise 16x1` ->
`Conv 1x1 (16)` -> ELU -> `average pool 8x1` -> `Dense (4)` -> softmax.

## The data

The recordings are the
[EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P) v1.0.0 on
PhysioNet: 109 people, 64 electrodes, 160 samples per second. `eeg_data.py`
reads them with numpy alone and follows Wang et al.: 105 people (88, 92, 100
and 104 have recordings of a different shape), 21 trials of each class per
person, 38 electrodes, the first 2 seconds after the cue. It low-pass filters
the signal, keeps every third sample, and `train.py` divides the microvolts by
50 and cuts them to +-5.

Two things to know before reading much into the accuracy:

  * "Rest" comes from a separate recording made before the others, while the
    three imagined movements share recordings. Rest is the class the network
    recognizes best (72%), and differences between recordings may help it.
  * The accuracy varies more between groups of people (59% to 68%) than
    between any two forms of the network.

The recordings are not in this repository. The 20 trials in `reference.hpp`
are extracts under the Open Data Commons Attribution License v1.0; see
[`LICENSE-DATA`](LICENSE-DATA).

> Contains information from the EEG Motor Movement/Imagery Dataset v1.0.0,
> which is made available under the ODC Attribution License.

## Build and run

```bash
make release
make run          # both models on the 20 committed trials, compared with TFLM
make bench        # microseconds per trial on the host
make golden       # the int8 outputs
make plot         # needs matplotlib in a venv
```

Retraining needs the recordings and a venv with `numpy`, `tensorflow` and the
`tflite-micro` version `apps/import_tflite/requirements.txt` pins:

```bash
make data DATA=<directory>                                  # about 1.7 GB, checked against SHA-256 sums
make regenerate DATA=<directory> PY=<venv python>           # fold 4: models, headers, test_set.bin
make test-set                                               # every test trial of fold 4
make cross-validate DATA=<directory> PY=<venv python> FOLD=0  # one of the other folds, 0 to 3
```

![Accuracy per fold, confusion and memory](../../docs/assets/plots/tflite_eegnet_int8.png)

## Files

| File | What |
|---|---|
| `fetch_data.py`, `eeg_data.py`, `train.py` | download, trials, training and conversion |
| `models/*.tflite` | the two int8 models |
| `published_*.hpp`, `swapped_*.hpp` | the generated tinymind models |
| `reference.hpp` | 20 test trials and TFLM's outputs for them |
| `cross_validation.csv` | accuracy and confusion of every fold |

## References

- V. J. Lawhern et al., "EEGNet: a compact convolutional neural network for
  EEG-based brain-computer interfaces", J. Neural Eng. 15(5), 2018.
- X. Wang, M. Hersche, B. Tomekce, B. Kaya, M. Magno, L. Benini, "An Accurate
  EEGNet-based Motor-Imagery Brain-Computer Interface for Low-Power Edge
  Computing", 2020, <https://arxiv.org/abs/2004.00077>.
- G. Schalk, D. J. McFarland, T. Hinterberger, N. Birbaumer, J. R. Wolpaw,
  "BCI2000: a general-purpose brain-computer interface (BCI) system", IEEE
  Trans. Biomed. Eng. 51(6), 2004.
