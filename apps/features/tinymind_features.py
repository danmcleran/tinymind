"""
Copyright (c) 2026 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

"""Bit-exact Python mirror of cpp/qfeatures.hpp, for computing on the host the
same features a device computes, to train a model on them.

    time_stats(x, frac_bits=8)      QTimeStats<len(x), frac_bits>
    BandEnergies(...)(frames)       QBandEnergies<n, bands, log_frac_bits>

and the table builders the header's users call on the host:

    hann_window(n)                  buildQHannWindow (qmel.hpp)
    fft_twiddles(n)                 buildQFFTTwiddles (qcalibration.hpp)
    log_spaced_band_edges(...)      buildQLogSpacedBandEdges
    band_edges_from_hz(...)         buildQBandEdgesFromHz
    bands_from_edges(edges)         buildQBandsFromEdges

write_tables_header() writes a C++ header holding a BandEnergies' tables, so
the device uses exactly the tables the host did. Needs numpy. `make test`
checks every function against the C++ header, bit for bit.
"""

import math
from typing import NamedTuple

import numpy as np

TIME_STATS_FIELDS = ("mean", "rms", "stddev", "peak", "peak_to_peak", "crest",
                     "skewness", "kurtosis", "zero_crossings")


class TimeStats(NamedTuple):
    """QTimeStatsResult: every field but zero_crossings in Q(frac_bits)."""
    mean: int
    rms: int
    stddev: int
    peak: int
    peak_to_peak: int
    crest: int
    skewness: int
    kurtosis: int
    zero_crossings: int


# --- shared integer helpers (qfeatures_detail) ------------------------------

def _round_div(num: int, den: int) -> int:
    """roundDivSigned: num / den rounded to nearest, halves up."""
    return (2 * num + den) // (2 * den)


def _round_sqrt_from_quarter(quarter: int) -> int:
    """roundSqrtFromQuarter: sqrt(v) rounded to nearest from floor(4 v)."""
    r = math.isqrt(quarter >> 2)
    return r + 1 if quarter >= 4 * r * r + 4 * r + 1 else r


def _div_frac(num: int, den: int, frac: int) -> int:
    """divFrac: floor(num * 2^frac / den)."""
    return (num << frac) // den


def _scaled31(x: int) -> tuple[int, int]:
    """scaled31: x truncated to its top 31 bits, as (mantissa, exponent)."""
    shift = max(0, x.bit_length() - 31)
    return x >> shift, shift


def _multiply(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    m, e = _scaled31(a[0] * b[0])
    return m, e + a[1] + b[1]


def _ratio_frac(a: tuple[int, int], b: tuple[int, int], frac: int) -> int:
    """ratioFrac: floor(a / b * 2^frac) of two scaled31 values."""
    k = a[1] - b[1] + frac
    if k >= 0:
        return (a[0] << k) // b[0]
    return 0 if k <= -64 else (a[0] // b[0]) >> (-k)


# --- QTimeStats ---------------------------------------------------------------

def time_stats(x, frac_bits: int = 8) -> TimeStats:
    """QTimeStats<len(x), frac_bits>::forward on one window of int16 samples."""
    v = np.asarray(x, dtype=np.int64)
    n = v.size
    if not 2 <= n <= 16384:
        raise ValueError("window length must be 2 to 16384")
    if not 0 <= frac_bits <= 14:
        raise ValueError("frac_bits must be in 0..14")
    if v.min() < -32768 or v.max() > 32767:
        raise ValueError("samples must be int16")

    total = int(v.sum())
    sum_squares = int((v * v).sum())
    lowest = int(v.min())
    highest = int(v.max())
    max_deviation = max(n * highest - total, total - n * lowest)
    centred_squares = n * sum_squares - total * total

    two_frac = 2 * frac_bits
    one = 1 << frac_bits
    mean = _round_div(total * one, n)
    rms = _round_sqrt_from_quarter(_div_frac(sum_squares, n, two_frac + 2))
    stddev = _round_sqrt_from_quarter(_div_frac(centred_squares, n * n, two_frac + 2))
    peak = _round_div(max_deviation * one, n)
    peak_to_peak = (highest - lowest) * one

    if highest == lowest:
        return TimeStats(mean, rms, stddev, peak, peak_to_peak, 0, 0, 0, 0)

    crest = _round_sqrt_from_quarter(_div_frac(max_deviation * max_deviation, centred_squares, two_frac + 2))

    non_negative = (n * v - total) >= 0
    crossings = int(np.count_nonzero(non_negative[1:] != non_negative[:-1]))

    range_bits = (highest - lowest).bit_length()
    scale = 1 << (16 - range_bits)
    origin = _round_div(total * scale, n)
    c = v * scale - origin
    c2 = c * c
    t1 = int(c.sum())
    t2 = int(c2.sum())
    t3 = int((c2 * c).sum())
    # c^4 reaches 2^64: sum it as (hi 2^16 + lo)^2 in three int64 parts.
    hi = c2 >> 16
    lo = c2 & 0xFFFF
    t4 = (int((hi * hi).sum()) << 32) + (int((hi * lo).sum()) << 17) + int((lo * lo).sum())

    a2 = n * t2 - t1 * t1
    a3 = n * n * t3 - 3 * n * t2 * t1 + 2 * t1 ** 3
    a4 = n ** 3 * t4 - 4 * n * n * t3 * t1 + 6 * n * t2 * t1 * t1 - 3 * t1 ** 4

    s2 = _scaled31(a2)
    s2_squared = _multiply(s2, s2)
    pearson = _ratio_frac(_scaled31(a4), s2_squared, frac_bits + 1)
    kurtosis = ((pearson + 1) >> 1) - 3 * one

    s3 = _scaled31(abs(a3))
    skew_quarter = _ratio_frac(_multiply(s3, s3), _multiply(s2_squared, s2), two_frac + 2)
    skew = _round_sqrt_from_quarter(skew_quarter)
    skewness = -skew if a3 < 0 else skew

    return TimeStats(mean, rms, stddev, peak, peak_to_peak, crest, skewness, kurtosis, crossings)


def time_stats_batch(windows, frac_bits: int = 8) -> np.ndarray:
    """time_stats over each row of a (windows, N) array: an int64 array of
    shape (windows, 9), columns in TIME_STATS_FIELDS order."""
    w = np.asarray(windows)
    return np.array([tuple(time_stats(row, frac_bits)) for row in w], dtype=np.int64).reshape(len(w), 9)


# --- table builders -----------------------------------------------------------

def _lround(x: float) -> int:
    """C's lround: halves away from zero."""
    if x < 0.0:
        return -_lround(-x)
    whole = math.floor(x)
    return int(whole) + (1 if x - whole >= 0.5 else 0)  # x + 0.5 would itself round


def hann_window(n: int, periodic: bool = True) -> np.ndarray:
    """buildQHannWindow: a Hann window in Q1.15, 1.0 stored as 32767."""
    if n == 1:
        return np.array([32767], dtype=np.int16)
    denominator = float(n if periodic else n - 1)
    out = []
    for i in range(n):
        w = 0.5 - 0.5 * math.cos(2.0 * 3.14159265358979323846 * float(i) / denominator)
        out.append(min(_lround(w * 32768.0), 32767))
    return np.array(out, dtype=np.int16)


def fft_twiddles(n: int) -> tuple[np.ndarray, np.ndarray]:
    """buildQFFTTwiddles: Q1.15 cos and sin of -2 pi k / n, k < n / 2."""
    two_pi = 6.283185307179586476925286766559
    cos_out = []
    sin_out = []
    for k in range(n // 2):
        phase = -two_pi * float(k) / float(n)
        cos_out.append(max(-32768, min(32767, _lround(math.cos(phase) * 32768.0))))
        sin_out.append(max(-32768, min(32767, _lround(math.sin(phase) * 32768.0))))
    return np.array(cos_out, dtype=np.int16), np.array(sin_out, dtype=np.int16)


def bands_from_edges(edges) -> tuple[np.ndarray, np.ndarray]:
    """buildQBandsFromEdges: (band_start, band_length) from bin edges."""
    e = [int(v) for v in edges]
    start = e[:-1]
    length = [max(0, b - a) for a, b in zip(e[:-1], e[1:])]
    return np.array(start, dtype=np.uint16), np.array(length, dtype=np.uint16)


def band_edges_from_hz(n_fft: int, sample_rate: float, edges_hz) -> np.ndarray:
    """buildQBandEdgesFromHz: bin edges ceil(f * n_fft / sample_rate),
    limited to [0, n_fft / 2 + 1] and to 65,535. Raises ValueError where the
    C++ returns false."""
    rate = float(sample_rate)
    hz = [float(f) for f in edges_hz]
    if not (math.isfinite(rate) and rate > 0.0):
        raise ValueError(f"the sample rate {rate} is not finite and above 0")
    if any(math.isnan(f) for f in hz) or any(b < a for a, b in zip(hz, hz[1:])):
        raise ValueError("a band edge is a NaN or lower than the one before it")
    limit = float(min(n_fft // 2 + 1, 65535))
    out = []
    for f in hz:
        # Limited before ceil, which raises for an infinity.
        b = min(max(f * float(n_fft) / rate, 0.0), limit)
        out.append(int(math.ceil(b)))
    return np.array(out, dtype=np.uint16)


def log_spaced_band_edges(first_bin: int, end_bin: int, num_bands: int) -> np.ndarray:
    """buildQLogSpacedBandEdges: num_bands + 1 geometrically spaced bin
    edges from first_bin to end_bin, each band at least one bin wide.
    Raises ValueError where the C++ returns false."""
    if num_bands < 1 or first_bin < 1 or end_bin > 65535 or end_bin - first_bin < num_bands:
        raise ValueError(
            "needs at least one band, a first bin of at least 1, an end bin of at most 65,535 "
            "and a bin for every band")
    low = float(first_bin)
    ratio = float(end_bin) / low
    edges = [first_bin]
    for j in range(1, num_bands):
        e = int(math.floor(low * math.pow(ratio, float(j) / float(num_bands)) + 0.5))
        edges.append(max(e, edges[j - 1] + 1))
    edges.append(end_bin)
    for j in range(num_bands - 1, 0, -1):
        edges[j] = min(edges[j], edges[j + 1] - 1)
    return np.array(edges, dtype=np.uint16)


# --- QRFFT1D ------------------------------------------------------------------

def _saturate16(v):
    return np.clip(v, -32768, 32767)


def _q15(a, b):
    return (a * b) >> 15


def _bit_reverse(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        x, r = i, 0
        for _ in range(bits):
            r = (r << 1) | (x & 1)
            x >>= 1
        out[i] = r
    return out


def rfft(frames: np.ndarray, twiddle_cos: np.ndarray, twiddle_sin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QRFFT1D<N>::forward over each row of (frames, N) int16 values: the
    N / 2 + 1 bins' real and imaginary parts, as int64 arrays."""
    x = np.asarray(frames, dtype=np.int64)
    n = x.shape[1]
    m = n // 2
    if n < 4 or n & (n - 1):
        raise ValueError("FFT length must be a power of two, at least 4")
    wc = np.asarray(twiddle_cos, dtype=np.int64)
    ws = np.asarray(twiddle_sin, dtype=np.int64)

    # Bit-reversed load of the packed samples fused with the first stage.
    rev = _bit_reverse(m)
    j0 = rev[0::2]
    j1 = rev[1::2]
    a_re, a_im = x[:, 2 * j0], x[:, 2 * j0 + 1]
    b_re, b_im = x[:, 2 * j1], x[:, 2 * j1 + 1]
    re = np.empty((x.shape[0], m), dtype=np.int64)
    im = np.empty((x.shape[0], m), dtype=np.int64)
    re[:, 0::2] = (a_re + b_re) >> 2
    im[:, 0::2] = (a_im + b_im) >> 2
    re[:, 1::2] = (a_re - b_re) >> 2
    im[:, 1::2] = (a_im - b_im) >> 2

    # The remaining scaled radix-2 stages of the m-point FFT.
    half = 2
    while half < m:
        stride = m // half
        w_cos = wc[np.arange(half) * stride]
        w_sin = ws[np.arange(half) * stride]
        r = re.reshape(x.shape[0], m // (2 * half), 2, half)
        i = im.reshape(x.shape[0], m // (2 * half), 2, half)
        top_re, top_im = r[:, :, 0, :].copy(), i[:, :, 0, :].copy()
        bot_re, bot_im = r[:, :, 1, :], i[:, :, 1, :]
        t_re = _q15(w_cos, bot_re) - _q15(w_sin, bot_im)
        t_im = _q15(w_cos, bot_im) + _q15(w_sin, bot_re)
        r[:, :, 0, :] = _saturate16((top_re + t_re) >> 1)
        i[:, :, 0, :] = _saturate16((top_im + t_im) >> 1)
        r[:, :, 1, :] = _saturate16((top_re - t_re) >> 1)
        i[:, :, 1, :] = _saturate16((top_im - t_im) >> 1)
        half <<= 1

    # Split step.
    out_re = np.empty((x.shape[0], m + 1), dtype=np.int64)
    out_im = np.empty((x.shape[0], m + 1), dtype=np.int64)
    out_re[:, 0] = _saturate16(re[:, 0] + im[:, 0])
    out_re[:, m] = _saturate16(re[:, 0] - im[:, 0])
    out_im[:, 0] = 0
    out_im[:, m] = 0

    def split(ar, ai, br, bi, w_cos, w_sin):
        even_re = (ar + br) >> 1
        even_im = (ai - bi) >> 1
        odd_re = (ai + bi) >> 1
        odd_im = (br - ar) >> 1
        t_re = _q15(w_cos, odd_re) - _q15(w_sin, odd_im)
        t_im = _q15(w_cos, odd_im) + _q15(w_sin, odd_re)
        return _saturate16(even_re + t_re), _saturate16(even_im + t_im)

    k = np.arange(1, m // 2 + 1)
    out_re[:, k], out_im[:, k] = split(re[:, k], im[:, k], re[:, m - k], im[:, m - k], wc[k], ws[k])
    k = k[m - k != k]
    out_re[:, m - k], out_im[:, m - k] = split(re[:, m - k], im[:, m - k], re[:, k], im[:, k], wc[m - k], ws[m - k])
    return out_re, out_im


# --- logarithms (qmel_detail) -------------------------------------------------

_LOG2_TABLE = (
    0, 47667823, 93912511, 138816582, 182455581, 224898839, 266210141, 306448299,
    345667660, 383918542, 421247625, 457698295, 493310944, 528123241, 562170370, 595485245,
    628098702, 660039669, 691335320, 722011213, 752091421, 781598637, 810554283, 838978604,
    866890747, 894308843, 921250079, 947730758, 973766362, 999371606, 1024560487, 1049346328,
    1073741824,
)
_LN2_Q31 = 1488522236


def log2_q30(x: int) -> int:
    """qmel_detail::log2Q30: log2(x) in Q.30 for 0 < x < 2^64."""
    msb = x.bit_length() - 1
    normalized = (x << (63 - msb)) & 0xFFFFFFFFFFFFFFFF
    index = (normalized >> 58) & 31
    remainder = (normalized >> 26) & 0xFFFFFFFF
    low = _LOG2_TABLE[index]
    high = _LOG2_TABLE[index + 1]
    return (msb << 30) + low + (((high - low) * remainder) >> 32)


def natural_log_from_log2_q30(log2_q30_value: int, frac_bits: int) -> int:
    """qmel_detail::naturalLogFromLog2Q30<frac_bits>."""
    shift = 16 + 31 - frac_bits
    return ((log2_q30_value >> 14) * _LN2_Q31 + (1 << (shift - 1))) >> shift


# --- QBandEnergies ------------------------------------------------------------

class BandEnergies:
    """QBandEnergies<n, len(band_start), log_frac_bits> with its tables.
    Calling it on a (frames, n) int16 array returns (log_energy, broadband,
    peak_bin, centroid) as int64 arrays of shapes (frames, bands), (frames,),
    (frames,) and (frames,)."""

    def __init__(self, n: int, band_start, band_length, first_bin: int, last_bin: int,
                 window=None, log_floor: int = -32768, log_frac_bits: int = 8):
        if n < 4 or n > 16384 or n & (n - 1):
            raise ValueError("frame length must be a power of two, 4 to 16384")
        if not 0 <= log_frac_bits <= 14:
            raise ValueError("log_frac_bits must be in 0..14")
        self.n = n
        self.band_start = np.asarray(band_start, dtype=np.uint16)
        self.band_length = np.asarray(band_length, dtype=np.uint16)
        if self.band_start.shape != self.band_length.shape or self.band_start.size == 0:
            raise ValueError("band_start and band_length must be equal, nonzero lengths")
        if np.any(self.band_start.astype(np.int64) + self.band_length > n // 2 + 1):
            raise ValueError("a band runs past bin n / 2")
        if not 0 <= first_bin <= last_bin <= n // 2:
            raise ValueError("need 0 <= first_bin <= last_bin <= n / 2")
        self.first_bin = first_bin
        self.last_bin = last_bin
        self.window = hann_window(n) if window is None else np.asarray(window, dtype=np.int16)
        self.twiddle_cos, self.twiddle_sin = fft_twiddles(n)
        self.log_floor = log_floor
        self.log_frac_bits = log_frac_bits

    def _log(self, energy: int, offset_q30: int) -> int:
        if energy == 0:
            return self.log_floor
        value = natural_log_from_log2_q30(log2_q30(energy) + offset_q30, self.log_frac_bits)
        return min(max(value, self.log_floor), 32767)

    def __call__(self, frames):
        x = np.asarray(frames, dtype=np.int64)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.n:
            raise ValueError(f"frames must have {self.n} samples")
        count = x.shape[0]
        bands = self.band_start.size
        log_energy = np.full((count, bands), self.log_floor, dtype=np.int64)
        broadband = np.full(count, self.log_floor, dtype=np.int64)
        peak_bin = np.full(count, self.first_bin, dtype=np.int64)
        centroid = np.zeros(count, dtype=np.int64)

        z = x * self.window.astype(np.int64)
        max_abs = np.abs(z).max(axis=1)
        live = max_abs > 0
        if not np.any(live):
            return log_energy, broadband, peak_bin, centroid
        z = z[live]
        shift = np.array([int(v).bit_length() - 1 - 14 for v in max_abs[live]], dtype=np.int64)
        right = np.maximum(shift, 0)[:, None]
        left = np.maximum(-shift, 0)[:, None]
        u = (z >> right) << left
        re, im = rfft(u, self.twiddle_cos, self.twiddle_sin)
        power = re * re + im * im

        log2_n = self.n.bit_length() - 1
        rows = np.flatnonzero(live)
        for row, s, p in zip(rows, shift, power):
            offset = (2 * log2_n - 60 + 2 * int(s)) << 30
            for b in range(bands):
                start = int(self.band_start[b])
                energy = int(p[start:start + int(self.band_length[b])].sum())
                log_energy[row, b] = self._log(energy, offset)
            span = p[self.first_bin:self.last_bin + 1]
            total = int(span.sum())
            broadband[row] = self._log(total, offset)
            peak_bin[row] = self.first_bin + int(np.argmax(span))
            if total:
                moment = sum(int(v) * (self.first_bin + k) for k, v in enumerate(span))
                centroid[row] = (_div_frac(moment, total, 9) + 1) >> 1
        return log_energy, broadband, peak_bin, centroid


def write_tables_header(path: str, bands: BandEnergies, prefix: str = "kFeatures") -> None:
    """Write a C++ header with a BandEnergies' window, twiddles and band
    tables, named <prefix>Window, <prefix>TwiddleCos, <prefix>TwiddleSin,
    <prefix>BandStart and <prefix>BandLength."""
    def array(ctype, name, values, per_line=12):
        values = [int(v) for v in values]
        rows = [", ".join(str(v) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
        body = ",\n    ".join(rows)
        return f"static const {ctype} {name}[{len(values)}] = {{\n    {body}\n}};\n"

    text = ("// Generated by apps/features/tinymind_features.py; do not edit.\n"
            "#pragma once\n\n#include <cstdint>\n\n"
            f"// QBandEnergies<{bands.n}, {bands.band_start.size}, {bands.log_frac_bits}>: "
            f"first_bin {bands.first_bin}, last_bin {bands.last_bin}, log_floor {bands.log_floor}.\n"
            + array("int16_t", f"{prefix}Window", bands.window)
            + array("int16_t", f"{prefix}TwiddleCos", bands.twiddle_cos)
            + array("int16_t", f"{prefix}TwiddleSin", bands.twiddle_sin)
            + array("uint16_t", f"{prefix}BandStart", bands.band_start)
            + array("uint16_t", f"{prefix}BandLength", bands.band_length))
    with open(path, "w", encoding="ascii") as f:
        f.write(text)
