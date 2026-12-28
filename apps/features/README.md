# apps/features

A bit-exact Python mirror of [`cpp/qfeatures.hpp`](../../cpp/qfeatures.hpp),
for computing on the host the same features a device computes, so that a
model is trained on exactly the numbers it will see.

| Python | C++ |
|---|---|
| `time_stats(window, frac_bits=8)` | `QTimeStats<N, FracBits>::forward` |
| `time_stats_batch(windows, frac_bits=8)` | the same, one row per window |
| `BandEnergies(n, band_start, band_length, first_bin, last_bin, window=None, log_floor=-32768, log_frac_bits=8)(frames)` | `QBandEnergies<N, NumBands, LogFracBits>::forward` |
| `hann_window(n)` | `buildQHannWindow` (`qmel.hpp`) |
| `fft_twiddles(n)` | `buildQFFTTwiddles` (`qcalibration.hpp`) |
| `bands_from_edges(edges)` | `buildQBandsFromEdges` |
| `band_edges_from_hz(n_fft, sample_rate, edges_hz)` | `buildQBandEdgesFromHz` |
| `log_spaced_band_edges(first_bin, end_bin, num_bands)` | `buildQLogSpacedBandEdges` (raises `ValueError` where the C++ returns `false`) |

`time_stats` returns a `TimeStats` named tuple (`mean`, `rms`, `stddev`,
`peak`, `peak_to_peak`, `crest`, `skewness`, `kurtosis`, `zero_crossings`,
all but the last in Q(frac_bits)); `time_stats_batch` returns the same as
columns of an int64 array. A `BandEnergies` called on a `(frames, n)` int16
array returns the band log energies `(frames, bands)` and the broadband log
energy, peak bin and centroid `(frames,)`, as `QBandEnergies` writes them.

```python
import numpy as np
import tinymind_features as tf

edges = tf.log_spaced_band_edges(1, 128, 16)          # 16 bands over bins 1..127
start, length = tf.bands_from_edges(edges)
bands = tf.BandEnergies(256, start, length, first_bin=1, last_bin=127)

log_energy, broadband, peak_bin, centroid = bands(frames)   # frames: (count, 256) int16
stats = tf.time_stats_batch(frames)                          # (count, 9)

tf.write_tables_header("vibe_tables.hpp", bands, prefix="kVibe")
```

`write_tables_header` writes the window, twiddle and band tables a
`BandEnergies` uses as C++ arrays (`<prefix>Window`, `<prefix>TwiddleCos`,
`<prefix>TwiddleSin`, `<prefix>BandStart`, `<prefix>BandLength`), so the
device runs with the tables the training features came from:

```cpp
#include "qfeatures.hpp"
#include "vibe_tables.hpp"

const tinymind::QBandEnergies<256, 16> bands = {kVibeWindow, kVibeTwiddleCos, kVibeTwiddleSin,
                                                kVibeBandStart, kVibeBandLength, 1, 127, -32768};
```

`make test` (numpy and a host g++; run it in a venv, for example
`make test PYTHON=../../.venv-plot/bin/python`) compiles the header into
small drivers and checks every function above against it bit for bit, over
noise, tones, impulses, DC offsets, the int16 rails and constant windows,
and checks `time_stats` against the float definitions (`scipy.stats.skew`
and `kurtosis` with their defaults). CI runs
it through `make check-host-tools`; run it after any change to `qfeatures.hpp`, to the log helpers in `qmel.hpp`, or to
`qfft1d.hpp`.
