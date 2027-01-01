#!/usr/bin/env python3
# Copyright (c) 2027 Dan McLeran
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

"""Heartbeats of the MIT-BIH Arrhythmia Database, read with numpy alone.

A beat is a stretch of the ECG around the position the database gives for it,
the average of the beats before it, and how early it came. Its label is one of three classes, in
the grouping of ANSI/AAMI EC57 with the fusion beats counted as ventricular:

  0 N  normal, and also bundle branch block and escape beats
  1 S  supraventricular: early beats from above the ventricles
  2 V  ventricular, and fusions of a ventricular and a normal beat

The 15 beats the database could not classify are left out, but their positions
still count as beats for the spacing of the others.

Everything here can be computed while the ECG is being recorded: nothing looks
at a whole recording.
"""

import os

import numpy as np

# The split of de Chazal et al. (2004): no person in both halves, and none of
# the four recordings with paced beats (102, 104, 107, 217). Recordings 201
# and 202 are the same man, so 201 is not used for training here.
TRAIN = (101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 203, 205, 207, 208, 209, 215, 220, 223, 230)
TEST = (100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234)
CLASSES = ("N", "S", "V")

# The annotation codes of beats (WFDB's ecgcodes.h) and their classes. Fusion
# beats are class V; FUSION marks them so that V can be counted without them.
N, S, V, UNKNOWN = 0, 1, 2, 3
FUSION = 6
BEATS = {1: N, 2: N, 3: N, 11: N, 34: N,        # normal, left and right bundle branch block, junctional and atrial escape
         4: S, 7: S, 8: S, 9: S,                # aberrated atrial, junctional, atrial, supraventricular premature
         5: V, 10: V, FUSION: V,                # premature ventricular contraction, ventricular escape, fusion
         12: UNKNOWN, 13: UNKNOWN, 38: UNKNOWN}  # paced, unclassifiable, fusion of paced and normal

RATE = 360             # samples per second in the database
STEP = 3               # every third sample is kept: 120 per second
LOW_PASS_HZ = 40.0
LOW_PASS_TAPS = 31     # a delay of 15 samples, 42 ms
HIGH_PASS_HZ = 0.5     # against baseline wander
MILLIVOLTS = 3.0       # the network's input is millivolts / 3, cut to +-1
RECENT = 10            # intervals the recent spacing is averaged over
SLOW = 32              # the slow averages move by 1 / 32 of the difference with every beat


def read_signal(path, record, lead="MLII"):
    """The lead in millivolts, 360 samples per second (WFDB format 212)."""
    with open(os.path.join(path, f"{record}.hea")) as f:
        lines = [line.split() for line in f if not line.startswith("#")]
    signals, rate, samples = int(lines[0][1]), int(lines[0][2]), int(lines[0][3])
    channel = next(i for i, line in enumerate(lines[1:1 + signals]) if line[-1] == lead)
    spec = lines[1 + channel]
    if signals != 2 or rate != RATE or spec[1] != "212":
        raise ValueError(f"{record}: expected two signals in format 212 at {RATE} samples per second")
    raw = np.fromfile(os.path.join(path, f"{record}.dat"), np.uint8).reshape(-1, 3).astype(np.int32)
    value = (raw[:, 0] | (raw[:, 1] & 0x0F) << 8) if channel == 0 else (raw[:, 2] | (raw[:, 1] & 0xF0) << 4)
    value = np.where(value > 2047, value - 4096, value)[:samples]
    return (value - int(spec[4])) / float(spec[2])


def read_beats(path, record):
    """(positions, codes) of the beats in the reference annotations."""
    words = np.fromfile(os.path.join(path, f"{record}.atr"), "<u2").tolist()
    time, i, positions, codes = 0, 0, [], []
    while i < len(words) and words[i] != 0:
        code, interval = words[i] >> 10, words[i] & 0x3FF
        i += 1
        if code == 59:                      # a long interval: 32 bits, high word first
            skip = words[i] << 16 | words[i + 1]
            time += skip - (1 << 32 if skip >> 31 else 0)
            i += 2
        elif code == 63:                    # text, padded to a whole word
            i += (interval + 1) // 2
        elif code < 60:                     # 60 to 62 change a field and take no time
            time += interval
            if code in BEATS:
                positions.append(time)
                codes.append(code)
    return np.array(positions), np.array(codes)


def filtered(millivolts):
    """Low-pass filter, every third sample, then a one-pole high-pass.
    Sample i of the result is at sample 3 * i of the recording."""
    n = np.arange(LOW_PASS_TAPS) - LOW_PASS_TAPS // 2
    taps = np.sinc(2 * LOW_PASS_HZ / RATE * n) * np.hamming(LOW_PASS_TAPS)
    pad = np.pad(millivolts, LOW_PASS_TAPS // 2, mode="edge")
    x = np.convolve(pad, taps / taps.sum(), mode="valid")[::STEP]
    rate = 1.0 - np.exp(-2.0 * np.pi * HIGH_PASS_HZ * STEP / RATE)
    level, out = x[0], np.empty_like(x)
    for i, v in enumerate(x):
        level += rate * (v - level)
        out[i] = v - level
    return out


def spacing(positions):
    """Five values for every beat that say how early it is, from the beats
    before it alone. Row b is for beat b + 2; the first two have none.

      0  the interval that ends with the beat, against the recent average
      1  the interval before that one, against the recent average
      2  the interval that ends with the beat, against the slow average
      3  the recent average against the slow average
      4  how irregular the recent intervals are: their mean change from one to
         the next, against the recent average

    "a against b" is a / b - 1. The recent average is that of the (up to) 10
    intervals before the beat's own; the slow one is a running average with a
    gain of 1/32. All are cut to +-1.
    """
    gaps = np.diff(positions).astype(float)
    rows, slow = [], gaps[0]
    for b in range(1, len(gaps)):
        recent = gaps[max(0, b - RECENT):b]
        usual = recent.mean()
        change = np.abs(np.diff(recent)).mean() if len(recent) > 1 else 0.0
        rows.append([gaps[b] / usual - 1, gaps[b - 1] / usual - 1, gaps[b] / slow - 1, usual / slow - 1, change / usual])
        slow += (gaps[b] - slow) / min(b + 1, SLOW)
    return np.clip(rows, -1.0, 1.0)


def load(path, records, before, after):
    """Every beat of the recordings with a whole window of `before` + `after`
    samples and two beats before it. Returns a dictionary:

      window     [beat, before + after] signal, scaled and cut to +-1
      usual      the same for the person's usual beat: a running average of the
                 windows before this one (the first beat's is its own)
      spacing    [beat, 5] see spacing()
      label      class; fusion is True for the fusion beats in class V
      record     recording number
      sample     the beat's position in the recording
      dropped    beats without a whole window or without two beats before them
    """
    parts = {k: [] for k in ("window", "usual", "spacing", "label", "fusion", "record", "sample")}
    dropped = 0
    for record in records:
        signal = np.clip(filtered(read_signal(path, record)) / MILLIVOLTS, -1.0, 1.0)
        positions, codes = read_beats(path, record)
        early = spacing(positions)
        usual, seen = None, 0
        for b, (position, code) in enumerate(zip(positions, codes)):
            at = int(round(position / STEP))
            whole = at >= before and at + after <= len(signal)
            if whole:
                window = signal[at - before:at + after]
                usual = window.copy() if usual is None else usual
            if BEATS[code] != UNKNOWN:
                if whole and b >= 2:
                    parts["window"].append(window)
                    parts["usual"].append(usual.copy())
                    parts["spacing"].append(early[b - 2])
                    parts["label"].append(BEATS[code])
                    parts["fusion"].append(code == FUSION)
                    parts["record"].append(record)
                    parts["sample"].append(position)
                else:
                    dropped += 1
            if whole:
                seen += 1
                usual += (window - usual) / min(seen, SLOW)
    data = {k: np.array(v) for k, v in parts.items()}
    for k in ("window", "usual", "spacing"):
        data[k] = data[k].astype(np.float32)
    data["dropped"] = dropped
    return data
