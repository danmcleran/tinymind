# tflite_fomo_digits_int8

Object detection in the style of FOMO (Edge Impulse's "Faster Objects, More
Objects") with a generated int8 model: digits are found and classified in
32 x 32 scenes, and each one is reported as a centroid rather than a box.
The model's last layer is a softmax over eleven classes (the background and
the ten digits) at every cell of an 8 x 8 grid, and `QFomoDecoder`
(`cpp/qfomo.hpp`) turns that map into detections: the cells whose best digit
score reaches a threshold, grouped by class into connected regions, each with
its class, peak score, size and score-weighted centroid.

Keras trains the model, TensorFlow's `TFLiteConverter` quantizes it to an
int8 `.tflite` file, and `apps/import_tflite` generates `weights.hpp` and
`model.hpp` from it with `fomo=10`, which also emits the
`ModelFomoDecoder` typedef sized for the model's grid. None of the model or
decoder code is written by hand.

## The scenes

Each scene is 32 x 32 pixels on the UCI optical digits' 0..16 scale. It
holds one to four digits of 8 x 8 pixels, placed so that no two overlap, and
16 pixels of faint clutter. A 32-bit linear congruential generator decides
everything: `train.py` composes 8,000 training scenes from `optdigits.tra`,
and 600 test scenes (1,522 digits) from `optdigits.tes`, which the C++
program composes again with the same generator, so the scenes need no data
file of their own. A digit's target is the cell that holds its middle pixel;
every other cell is background.

## The model

On 32x32x1 input: `Conv 3x3 (16) stride 2, ReLU` -> `Conv 3x3 (32), ReLU` ->
`Conv 3x3 (32) stride 2, ReLU` -> `Conv 1x1 (32), ReLU` -> `Conv 1x1 (11)`
-> softmax over the eleven classes at each of the 8 x 8 cells. `train.py`
trains it in Keras (Adam, 100 epochs, seed 1, deterministic ops, an object
cell weighted 100 times a background cell in the loss) and converts it with
full-integer int8 quantization (400 calibration scenes).

The converter's `SOFTMAX` runs over the last axis of the `[1, 8, 8, 11]`
output, so the importer generates `QSoftmaxFixedPoint1D<64, 11>`: 64 rows of
11, one per cell.

## Results

```
test scenes:                 600 (1522 digits)
outputs equal to TFLM's:     600 of 600 scenes
threshold 0.5:               1453 digits found, 56 false detections
precision / recall / F1:     0.963 / 0.955 / 0.959
mean centroid error:         1.66 pixels
arena / weights:             8960 / 15344 bytes
```

A detection counts as right when its class is a digit's and its centroid
falls inside that digit's 8 x 8 box, each digit matched at most once. Every
int8 output of all 600 scenes equals TensorFlow Lite for Microcontrollers'
(the driver compares a hash per scene and the number of detections the
decoder finds), so the detections are TFLM's as well. The centroid error is
the distance from a detection to the middle of its digit's box; with cells
4 pixels wide, a centroid at the middle of the right cell is up to 2.8
pixels away. Most digits light a single cell (24 of the 1,509 detections
have two), so the score weighting rarely has more than one cell to average.

On the build host (`make bench`, `-O3`) the model takes 207 µs per scene and
the decoder 0.26 µs. The activations live in an 8,960-byte arena, against
17,088 bytes with one buffer per layer output, and the decoder's workspace
is 3 bytes per cell (192 bytes).

![FOMO detections and the threshold curve](../../docs/assets/plots/tflite_fomo_digits_int8.png)

On the left are the first twelve test scenes: each digit's box dashed, and
each detection's centroid with its class, green when it is right and red
when it is not. On the right are precision and recall over all test scenes
as the threshold moves; with the softmax's scores close to 0 or 1, they
change little between 0.1 and 0.7.

## Build and run

```bash
make release
make run      # detections, agreement with TFLM, CSVs in output/
make bench    # output/tflite_fomo_digits_int8_bench.csv: microseconds per scene on the host
make golden   # output/tflite_fomo_digits_int8.golden: detections in the first 16 scenes
make plot     # output/tflite_fomo_digits_int8.png (needs matplotlib in a venv)
```

`make run` writes `output/tflite_fomo_digits_int8.csv` (every digit and
every detection: scene, class, position in pixels, cells, score and whether
it matched), `output/tflite_fomo_digits_int8_thresholds.csv` (precision and
recall over thresholds) and `output/tflite_fomo_digits_int8_scenes.csv` (the
pixels of the first 64 scenes). The program fails unless every output and
every detection count equals what `train.py` recorded from TFLM.

The model is built with `TINYMIND_ENABLE_FLOAT=0` and
`TINYMIND_ENABLE_STD=0`; only the driver's file I/O and timer are hosted.

## Regenerating the model

The `.tflite` model (`models/fomo_digits_int8.tflite`), the generated
headers and `reference.hpp` are committed. To rebuild them, run
`make regenerate`, which needs `apps/import_tflite`'s venv with TensorFlow
and `tflite-micro`. Training is deterministic, so the files come back
byte for byte.
