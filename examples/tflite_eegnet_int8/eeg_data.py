#!/usr/bin/env python3
# Copyright (c) 2026 Dan McLeran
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

"""Motor imagery trials from PhysioNet's EEG Motor Movement/Imagery Dataset.

Reads the EDF+ files fetch_data.py downloads, with numpy alone, and cuts them
into trials as Wang et al. (https://arxiv.org/abs/2004.00077) do, so that the
accuracy can be compared with theirs:

  * four classes: imagining the left fist or the right fist (runs 4, 8, 12),
    rest (21 windows of the eyes-open baseline, run 1) and imagining both feet
    (runs 6, 10, 14), 21 trials of each per subject;
  * 105 subjects: 88, 92, 100 and 104, whose runs do not have the same
    trials, are left out;
  * 38 of the 64 electrodes, and the first 2 seconds after the cue.

The signal is low-pass filtered and every third sample kept: 160 to 53.3
samples per second, 107 samples per trial. The filter is a 49-tap FIR one
that a device can run sample by sample. Being centred, it also reads the 24
samples (0.15 s) before the cue and the 24 after the 2-second window, so on a
device the decision comes 0.15 s after the window ends.
"""

import os

import numpy as np

CLASSES = ("left fist", "right fist", "rest", "feet")
EXCLUDED = (88, 92, 100, 104)
SUBJECTS = [s for s in range(1, 110) if s not in EXCLUDED]
# Indices into the recording's 64 signals: the 38 electrodes of Wang et al.
ELECTRODES = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 26, 28, 29, 31, 33, 35, 37, 40, 41, 42,
                       43, 46, 48, 50, 52, 54, 55, 57, 59, 60, 61, 62, 63])
RATE = 160             # samples per second in the recordings
DOWN = 3               # keep one sample in 3
SECONDS = 2.0
SAMPLES = 107          # ceil(2 s * 160 / 3)
TRIALS_PER_RUN = 7     # of each class
REST_TRIALS = 21
TAPS = 49


def lowpass():
    """Windowed-sinc low-pass filter, cut-off 24 Hz, unit gain at 0 Hz."""
    n = np.arange(TAPS) - TAPS // 2
    h = np.sinc(2 * 24.0 / RATE * n) * np.hamming(TAPS)
    return h / h.sum()


def read_edf(path):
    """(signals [64, samples] in microvolts, [(onset sample, label)])."""
    with open(path, "rb") as f:
        raw = f.read()
    header_bytes, records, signals = int(raw[184:192]), int(raw[236:244]), int(raw[252:256])
    seconds = float(raw[244:252])

    def field(offset, width):
        start = 256 + offset * signals
        return [raw[start + i * width:start + (i + 1) * width].decode("ascii").strip() for i in range(signals)]

    labels = field(0, 16)
    lo, hi = np.array(field(104, 8), float), np.array(field(112, 8), float)
    dlo, dhi = np.array(field(120, 8), float), np.array(field(128, 8), float)
    count = np.array(field(216, 8), int)
    data = np.frombuffer(raw, "<i2", offset=header_bytes, count=records * int(count.sum())).reshape(records, -1)
    start = np.concatenate([[0], np.cumsum(count)])
    eeg = [i for i in range(signals) if labels[i] != "EDF Annotations"]
    assert len(eeg) == 64 and len(set(count[eeg])) == 1, path
    rate = count[eeg[0]] / seconds
    x = np.stack([data[:, start[i]:start[i + 1]].reshape(-1) for i in eeg]).astype(np.float64)
    gain = ((hi - lo) / (dhi - dlo))[eeg][:, None]
    x = (x - dlo[eeg][:, None]) * gain + lo[eeg][:, None]
    note = labels.index("EDF Annotations")
    events = []
    for r in range(records):
        for entry in data[r, start[note]:start[note + 1]].tobytes().split(b"\0"):
            parts = entry.split(b"\x14")
            if len(parts) >= 2 and parts[1]:
                onset = float(parts[0].split(b"\x15")[0])
                events.append((int(round(onset * rate)), parts[1].decode("ascii")))
    return x, events, rate


def cut(x, onset):
    """The trial that starts at `onset`: [SAMPLES, electrodes], microvolts."""
    h, half = lowpass(), TAPS // 2
    at = onset + DOWN * np.arange(SAMPLES)
    window = x[ELECTRODES][:, np.clip(at[:, None] + np.arange(-half, half + 1), 0, x.shape[1] - 1)]
    return (window @ h).T


def load_subject(root, s):
    """(trials [84, SAMPLES, 38], labels [84])"""
    trials, labels = [], []

    def run(r):
        x, events, rate = read_edf(os.path.join(root, f"S{s:03d}", f"S{s:03d}R{r:02d}.edf"))
        assert rate == RATE, (s, r, rate)
        return x, events

    for r in (4, 8, 12, 6, 10, 14):
        x, events = run(r)
        for name, label in ((("T1", 0), ("T2", 1)) if r in (4, 8, 12) else (("T2", 3),)):
            onsets = [at for at, text in events if text == name][:TRIALS_PER_RUN]
            assert len(onsets) == TRIALS_PER_RUN, (s, r, name, len(onsets))
            for at in onsets:
                trials.append(cut(x, at))
                labels.append(label)
    x, _ = run(1)
    last = x.shape[1] - int(SECONDS * RATE) - TAPS // 2 - 1
    for at in np.linspace(TAPS // 2, last, REST_TRIALS).astype(int):
        trials.append(cut(x, int(at)))
        labels.append(2)
    return np.array(trials, np.float32), np.array(labels, np.int64)


def load(root, subjects, cache=None):
    """(trials, labels, subject of each trial), cached as one .npz file."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return z["x"], z["y"], z["s"]
    parts = [load_subject(root, s) for s in subjects]
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    who = np.repeat(subjects, [len(p[1]) for p in parts])
    if cache:
        np.savez(cache, x=x, y=y, s=who)
    return x, y, who
