---
title: EEGNet for Motor Imagery (int8)
parent: Examples
nav_order: 77
layout: default
---

# EEGNet for Motor Imagery (int8)

EEGNet, a small convolutional network for EEG signals, reads 2 seconds of brain activity from 38 electrodes and says whether the person imagined moving the left fist, the right fist or both feet, or was resting. It is trained in Keras on recordings of 84 people, tested on 21 others, converted to int8 by `TFLiteConverter`, and run by C++ that `apps/import_tflite` generated. Every output equals the one TensorFlow Lite for Microcontrollers (TFLM) computes.

## How it works

- **ELU as a table:** EEG networks use the ELU activation, which `TFLiteConverter` leaves in float: TFLM runs a dequantize, a float ELU and a quantize step for each one. The importer replaces the three with one 256-byte table that gives the same int8 values.
- **Electrodes first:** the published network filters each of the 38 electrodes in time and then combines them. Both steps are linear, so they can trade places after training. `train.py` rewrites the trained network to combine the electrodes into 16 signals first, which gives the same float probabilities to within 7e-7. The largest layer output shrinks from 32,528 to 1,712 bytes.
- **Two models:** both orders are converted, imported and committed. In int8 they round differently, so each is compared with TFLM running the same `.tflite` file.

## Results

Mean over five folds, each tested on 21 people the network was not trained on (guessing gives 25%):

| | float | int8, published order | int8, electrodes first |
|---|---:|---:|---:|
| accuracy | 64.4% | 63.9% | 64.4% |
| input + scratch arena | | 38,306 B | 7,490 B |
| weights | | 1,720 B | 2,064 B |
| time on a Cortex-M4 at 100 MHz | | 83.5 ms | 16.3 ms |
| TFLM with CMSIS-NN on the same board | | 236.9 ms | 22.5 ms |

- **Accuracy:** Wang et al. (2020) report 64.76% for the network of the same size. Single folds range from 59% to 68%: people differ far more than the forms of the network do.
- **Bit-exact:** all 14,112 outputs over the 1,764 test trials of the committed fold equal TFLM's.
- **Limits:** this is a benchmark task from the research literature, not a usable brain-computer interface or a medical device; about one answer in three is wrong. "Rest" comes from a separate recording, and differences between recordings may help the network recognize it.

The time of each layer is in [Benchmarks]({{ site.baseurl }}/benchmarks#eegnet-motor-imagery-eeg).

![EEGNet accuracy, confusion and memory]({{ site.baseurl }}/assets/plots/tflite_eegnet_int8.png)

## Build and run

```bash
cd examples/tflite_eegnet_int8
make release
make run       # both models on 20 committed test trials, compared with TFLM
make bench     # microseconds per trial on the host
make golden    # the int8 outputs
make plot      # needs matplotlib in a venv
```

The models, the generated headers and the 20 trials are committed. Retraining needs the recordings (`make data`, about 1.7 GB) and a venv with `numpy`, `tensorflow` and `tflite-micro`.

## Data

Contains information from the [EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P) v1.0.0 (Schalk et al., PhysioNet), which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

[Source and full write-up](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_eegnet_int8)
