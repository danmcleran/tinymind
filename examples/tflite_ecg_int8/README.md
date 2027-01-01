# tflite_ecg_int8

A network with 720 bytes of weights looks at every heartbeat of an ECG and sorts
it into one of three classes: normal (N), early and started above the
ventricles (S), or started in the ventricles (V). It is trained in Keras,
converted to int8 by `TFLiteConverter`, and run by C++ that
`apps/import_tflite` generated. It needs 480 bytes of scratch memory
and takes 9.1 ms per beat on a Cortex-M0+ at 32 MHz.

`tflite_ecg_int8.cpp` runs it on 60 test beats and fails unless every output
equals the one TensorFlow Lite for Microcontrollers (TFLM) computed.

**Its V output carries over to people it has not seen. Its S output does not**,
although it looked useful in cross-validation. Both results are below, and the
S output should not be used. This is an example of running a small model on a
microcontroller. It is not a medical device.

## Results

The network was trained on 21 people and tested on 22 others (49,650 beats).
"Found" is the share of a class's beats that the network names. "Right" is the
share of the beats it gives that name which belong there.

| | N found | N right | S found | S right | V found | V right |
|---|---:|---:|---:|---:|---:|---:|
| cross-validation, training people | 96.8% | 98.5% | 67.6% | 47.8% | 85.8% | 77.4% |
| test people, float, 5 trainings | 95.4% | 96.8% | 21.2% | 23.8% | 85.9% | 70.1% |
| **test people, committed int8 model** | **95.7%** | **96.8%** | **18.0%** | **22.2%** | **88.7%** | **72.3%** |
| the same without recording 232 | 95.7% | 98.9% | 33.6% | 11.7% | 88.7% | 76.8% |

The two float rows are means over five trainings. Between trainings of the
tested network, S found varies by 2.4 points (standard deviation), V found by
2.3 and V right by 5.9. The committed model is the first training, not the best
one. int8 costs nothing measurable: the float form of the same training finds
18.2% of S and 88.6% of V.

Overall accuracy is left out on purpose: calling every beat normal would score
89%.

### Why S fails on new people

  * S beats are recognized by their timing alone, and a few people have most of
    them. In training, one recording (209) has 383 of 816; in the test set one
    recording (232) has 1,381 of 1,836.
  * Cross-validation already showed how uneven this is. Over the seven groups of
    people, S found ranged from 36% to 89%.
  * In recording 232 most beats are S. The running averages a beat is compared
    with then consist mostly of early beats themselves, so an early beat does
    not stand out. The network finds 177 of its 1,381.
  * Without that recording the network finds a third of the S beats, but seven
    of eight S alarms are wrong; four people cause 74% of those.

Three classes were chosen from cross-validation, before the test people were
run. They were run once, and nothing was changed afterwards.

### What V leaves out

  * The class V holds ventricular beats and fusion beats, a mix of a normal and
    a ventricular one. Of the ventricular beats alone the network finds 96.9%;
    of the 388 fusion beats 20.6%. All but 26 of those come from one person
    (recording 213).
  * False V alarms are concentrated too: four of the 22 people cause 73% of
    them.

### What each part of the input adds

Cross-validation over the training people, mean of five trainings:

| Network | S found | S right | V found | V right |
|---|---:|---:|---:|---:|
| the chosen one | 67.6% | 47.8% | 85.8% | 77.4% |
| without the person's usual beat | 59.3% | 49.2% | 82.6% | 61.4% |
| timing only | 55.7% | 42.1% | 68.4% | 67.1% |
| one 2.1 s window, no timing, no usual beat | 4.1% | 11.2% | 72.9% | 59.7% |

### Time and memory

Per beat, compiled with `-O3`:

| Board | tinymind | TFLM with CMSIS-NN |
|---|---:|---:|
| NUCLEO-F411RE, Cortex-M4 at 100 MHz (tinymind with SMLAD) | 0.87 ms | 1.66 ms |
| NUCLEO-H753ZI, Cortex-M7 at 400 MHz (tinymind with SMLAD) | 0.13 ms | 0.27 ms |
| NUCLEO-L031K6, Cortex-M0+ at 32 MHz | 9.1 ms | does not fit in 32 KB of flash |
| RAM on the F411, with the input and the stack | 1,028 B | 8,528 B |

All 148,950 outputs over the test beats (`make test-set`) equal TFLM's. The
times do not include filtering the signal, finding the beats or averaging them.
They come from
[`benchmarks/framework_comparison_f411`](../../benchmarks/framework_comparison_f411/README.md#heartbeat-classifier-all-three-boards)
(`make SUITE=ecg`), which also lists the time of every layer.

## What the network sees

The signal is filtered (0.5 to 40 Hz) and reduced to 120 samples per second.
Every beat becomes 165 int8 values:

  * **80 samples, a third of a second before and after the beat**, twice: the
    difference from the person's usual beat, and the beat itself. The usual beat
    is a running average of the same window over the beats before this one, each
    moving it by 1/32 of the difference.
  * **Five numbers about timing:** the interval before the beat and the one
    before that, both against the average of the last ten; the same interval and
    that average against a slow average; and how irregular the last intervals
    were.

Everything comes from this beat and earlier ones, as on a device. The only thing
taken from after the beat is the last third of a second of its window.

The samples go through a convolution and three pairs of a depthwise and a 1 x 1
convolution, all with 8 channels, and a last depthwise layer that weighs the
five steps that are left. The timing goes through two small dense layers. A
final dense layer joins the two. In training its weights from the samples to N
and S are held at zero, so that the shape of a beat can only raise or lower V:
without that limit the network learned what the few training people look like,
and found fewer S beats in the others.

Two details matter for the converted model. The timing values pass through a
dense layer before they are joined with the rest, because `TFLiteConverter`
gives everything it joins one common scale. And S is drawn far more often in
training than it occurs, so its output is lowered by 1 afterwards, a value
chosen by cross-validation from 0, 1, 2 and 3.

## The data

The recordings are the
[MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305) v1.0.0 on
PhysioNet: 48 half-hour ECGs in which cardiologists labelled every beat.
`ecg_data.py` reads them with numpy alone, uses the lead MLII, and groups the
labels into classes as the AAMI recommends, with the fusion beats in V. The four
recordings with paced beats are left out, as usual.

The split is that of de Chazal et al. (2004), with one change. Recordings 201
and 202 are the same man, and the published split trains on 201 and tests on
202. Here 201 is left out, so that no person is on both sides. Most published
results include it and are not directly comparable.

  * **The positions of the beats are the database's.** A device has to find the
    beats first, and would miss some and place others wrongly. That is not
    included in these results.
  * In training every epoch draws 12,000 N, 4,000 S and 4,000 V beats, against
    44,000, 800 and 4,000 in the data.
  * 55 of the test beats and 49 of the training beats are left out: the first
    two of each recording have no interval to compare, and a few are too close
    to an end.

The recordings are not in this repository. The 60 beats in `reference.hpp` are
extracts under the Open Data Commons Attribution License v1.0; see
[`LICENSE-DATA`](LICENSE-DATA). They are 20 of each class, evenly spaced over
the test set, and do not show how good the network is.

> Contains information from the MIT-BIH Arrhythmia Database v1.0.0, which is
> made available under the ODC Attribution License.

## Build and run

```bash
make release
make run          # the 60 committed beats, compared with TFLM
make bench        # microseconds per beat on the host
make golden       # the int8 outputs
make plot         # needs matplotlib in a venv
```

Retraining needs the recordings and a venv with `numpy`, `tensorflow` and the
`tflite-micro` version `apps/import_tflite/requirements.txt` pins:

```bash
make data DATA=<directory>                                  # 77 MB, checked against SHA-256 sums
make cross-validate DATA=<directory> PY=<venv python> JOBS=8  # four networks, training people only
make regenerate DATA=<directory> PY=<venv python>           # model, headers, test_results.csv, test_set.bin
make test-set                                               # every test beat
```

![The input, cross-validation against new people, and the confusion](../../docs/assets/plots/tflite_ecg_int8.png)

## Files

| File | What |
|---|---|
| `fetch_data.py`, `ecg_data.py`, `train.py` | download, beats, training and conversion |
| `models/ecg_int8.tflite` | the int8 model |
| `ecg_model.hpp`, `ecg_weights.hpp` | the generated tinymind model |
| `reference.hpp` | 60 test beats and TFLM's outputs for them |
| `cross_validation.csv` | how four networks named the training people's beats, per training and fold |
| `test_results.csv` | how the chosen one named the test people's beats, per training and recording |

## References

- G. B. Moody, R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database", IEEE
  Eng. in Med. and Biol. 20(3), 2001.
- P. de Chazal, M. O'Dwyer, R. B. Reilly, "Automatic classification of
  heartbeats using ECG morphology and heartbeat interval features", IEEE Trans.
  Biomed. Eng. 51(7), 2004.
