# apps/uncertainty

Fits the combiner of `QTemporalUncertainty` in [`cpp/quncertainty.hpp`](../../cpp/quncertainty.hpp).

The tracker turns each frame of a classifier stream into four integer
features (Q16): how much the probabilities disagree with those 1, 2 and 4
frames back (Jensen-Shannon divergence), how far a feature vector has drifted
at the same lags (cosine), how often the predicted class flipped, and 1 - the
largest probability. A logistic map with Q12 integer weights turns them into a
score in [0, 255]. This tool chooses those weights.

`tinymind_uncertainty.py` mirrors the header's integer arithmetic exactly, so
the features it computes from recorded frames are the ones the device
computes. It fits the logistic map by Newton's method (with a small L2
penalty on the standardized features, so a feature with a small spread is
not shrunk toward 0) on frames labelled 1 (the prediction was wrong, or the frame is out
of distribution) or 0, rounds the weights to Q12, and writes them as C++.

```
python tinymind_uncertainty.py frames.npz -o uncertainty_combiner.hpp
```

`frames.npz` holds:

| Array | Shape | Meaning |
|---|---|---|
| `probabilities` | N x C | the stored softmax output of each frame |
| `labels` | N | 1 for a frame to abstain on, 0 otherwise |
| `features` | N x F, optional | a hidden layer's output, for the drift feature |
| `stream_start` | N, optional | true where a new stream begins (where the device calls `reset()`) |
| `probability_zero_point` | scalar, optional | default -128 (TFLite's int8 softmax) |
| `feature_zero_point` | scalar, optional | default 0 |
| `confidence` | N, optional | a Q16 single-frame score that replaces 1 - p_max, as passed to `observe()` (the logit margin times 257, say) |

It prints the AUROC of the fitted score and of the confidence alone on the
same frames, then writes `kUncertaintyWeights` and `kUncertaintyBias` for
`QTemporalUncertainty::setCombiner()`. A feature with no spread (drift, when
there are no feature vectors) keeps weight 0.

`examples/onnx_digits_int8` uses it on real digits (`make uncertainty-fit`).

## Tests

`make test PYTHON=../import_onnx/.venv/bin/python` (numpy and a host g++):

* the Python mirror against the compiled header, bit for bit, on random
  streams (int8 with and without features, int16, with resets), features,
  predicted class, logit and score;
* the emitted header compiles and gives the same scores;
* the log2 and sigmoid tables against double, and the AUROC helper;
* on synthetic streams whose errors come with unstable outputs, the fitted
  score beats confidence alone by more than 0.1 AUROC, on held-out frames
  too, and rounding the weights to Q12 moves the AUROC by under 0.01.
