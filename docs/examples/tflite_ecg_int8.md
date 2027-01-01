---
title: Heartbeat Classes from an ECG (int8)
parent: Examples
nav_order: 78
layout: default
---

# Heartbeat Classes from an ECG (int8)

A network with 720 bytes of weights looks at every heartbeat of an ECG and sorts it into one of three classes: normal (N), early and started above the ventricles (S), or started in the ventricles (V). It is trained in Keras, converted to int8 by `TFLiteConverter`, and run by C++ that `apps/import_tflite` generated. It takes 9.1 ms per beat on a Cortex-M0+ at 32 MHz, and every output equals the one TensorFlow Lite for Microcontrollers (TFLM) computes.

**Its V output carries over to people it has not seen. Its S output does not**, although it looked useful in cross-validation, and should not be used. This is an example of running a small model on a microcontroller. It is not a medical device.

## How it works

- **The input is a beat and the person's usual beat.** A running average of the earlier beats is subtracted from each new one. In cross-validation this raised the share of V alarms that are right from 61% to 77%.
- **Timing decides between N and S.** Five numbers say how early the beat is, from this beat and earlier ones only. The shape of the beat can only raise or lower V; without that limit the network learned what the few training people look like.
- **No person is on both sides.** The split is that of de Chazal et al. (2004), but recording 201 is left out of training, because it is the same man as recording 202 in the test set. Most published results include it and are not directly comparable.

## Results

Trained on 21 people, tested once on 22 others (49,650 beats). "Found" is the share of a class's beats that the network names; "right" is the share of the beats it gives that name which belong there.

| | N found | N right | S found | S right | V found | V right |
|---|---:|---:|---:|---:|---:|---:|
| cross-validation, training people | 96.8% | 98.5% | 67.6% | 47.8% | 85.8% | 77.4% |
| test people, float, 5 trainings | 95.4% | 96.8% | 21.2% | 23.8% | 85.9% | 70.1% |
| test people, committed int8 model | 95.7% | 96.8% | 18.0% | 22.2% | 88.7% | 72.3% |

- **S:** one of the 22 test people has 1,381 of the 1,836 S beats, and most of that person's beats are S, so an early beat does not stand out against the average. Without that recording the model finds 33.6%, and 11.7% of its S alarms are right.
- **V:** the class includes fusion beats, a mix of a normal and a ventricular beat. The model finds 96.9% of the ventricular beats and 20.6% of the 388 fusion beats.
- **Limits:** the positions of the beats are the database's. A device has to find the beats first, which adds errors of its own.

| Per beat, `-O3` | tinymind | TFLM with CMSIS-NN |
|---|---:|---:|
| Cortex-M4 at 100 MHz | 0.87 ms | 1.66 ms |
| Cortex-M7 at 400 MHz | 0.13 ms | 0.27 ms |
| Cortex-M0+ at 32 MHz | 9.1 ms | does not fit in 32 KB of flash |
| RAM on the Cortex-M4, with the input and the stack | 1,028 B | 8,528 B |

The full tables are in [Benchmarks]({{ site.baseurl }}/benchmarks#heartbeat-classifier).

![A ventricular beat, cross-validation against new people, and the confusion]({{ site.baseurl }}/assets/plots/tflite_ecg_int8.png)

## Build and run

```bash
cd examples/tflite_ecg_int8
make release
make run       # 60 committed test beats, compared with TFLM
make bench     # microseconds per beat on the host
make golden    # the int8 outputs
make plot      # needs matplotlib in a venv
```

The model, the generated headers and the 60 beats are committed. Retraining needs the recordings (`make data`, 77 MB) and a venv with `numpy`, `tensorflow` and `tflite-micro`.

## Data

Contains information from the [MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305) v1.0.0 (Moody and Mark, PhysioNet), which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

[Source and full write-up](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_ecg_int8)
