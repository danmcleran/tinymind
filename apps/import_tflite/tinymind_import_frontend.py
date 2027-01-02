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

TensorFlow Lite Micro audio front end importer: the audio preprocessor model
of TFLite Micro's micro_speech example (a graph of the signal library's
operators: SignalWindow, SignalFftAutoScale, SignalRfft, SignalEnergy,
SignalFilterBank, SignalFilterBankSquareRoot,
SignalFilterBankSpectralSubtraction, SignalPCAN and SignalFilterBankLog,
then an optional integer mapping to int8) becomes a C++ header with every
table and parameter of cpp/qmicrofrontend.hpp's QMicroFrontend. The front
end then gives the same features as TFLite Micro, bit for bit, the noise
estimate's state across frames included.

The model is read, never run. Anything outside the supported chain is
refused with the operator that does not fit.

    python tinymind_import_frontend.py audio_preprocessor_int8.tflite \
        --namespace micro_speech_frontend --out frontend.hpp
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tflite_flatbuffer as fb  # noqa: E402

GENERATOR = "tinymind_import_frontend"
UINT64, UINT32 = 12, 15

# kissfft's pi (kiss_fft.c and kiss_fftr.c), the same double as math.pi.
KISS_PI = 3.14159265358979323846264338327


def kiss_twiddles(fft_length: int) -> tuple[list, list]:
    """kissfft's fixed-point (16-bit) twiddles for kiss_fftr of
    fft_length: the fft_length / 2 point complex FFT's and the real-split
    step's, each as interleaved (real, imaginary) int16 values."""
    half = fft_length // 2

    def cexp(phase):
        return [int(math.floor(0.5 + 32767 * math.cos(phase))), int(math.floor(0.5 + 32767 * math.sin(phase)))]

    tw, sup = [], []
    for i in range(half):
        tw += cexp(-2 * KISS_PI * i / half)
    for i in range(half // 2):
        sup += cexp(-KISS_PI * ((i + 1) / half + 0.5))
    return tw, sup


class FrontendSpec:
    """The parameters and tables of one preprocessor model."""

    def __init__(self):
        self.window = None
        self.window_shift = 0
        self.fft_length = 0
        self.energy_start = 0
        self.energy_end = 0
        self.fb = {}
        self.noise = {}
        self.pcan_lut = None
        self.pcan_snr_shift = 0
        self.log_correction_bits = 0
        self.log_output_scale = 0
        self.int8_output = None     # (mul, add, div, offset, low, high), or None for int16 output

    @property
    def window_size(self) -> int:
        return len(self.window)

    @property
    def channels(self) -> int:
        return self.fb["num_channels"]


def _const(T, index, label, what, ttype=None, scalar=False):
    t = T[index]
    if t.data is None:
        raise ValueError(f"{label}: its {what} is not a constant")
    if ttype is not None and t.type != ttype:
        raise ValueError(f"{label}: its {what} is {t.type_name}, not {fb.TENSOR_TYPE_NAMES[ttype]}")
    data = np.asarray(t.data)
    if scalar:
        if data.size != 1:
            raise ValueError(f"{label}: its {what} has {data.size} values, not one")
        return int(data.ravel()[0])
    return data.ravel()


def parse_frontend(model) -> FrontendSpec:
    """Read a TFLite Micro audio preprocessor model into a FrontendSpec."""
    m = model if isinstance(model, fb.TfliteModel) else fb.read_tflite(model)
    if m.subgraph_count != 1 or len(m.inputs) != 1 or len(m.outputs) != 1:
        raise ValueError("the preprocessor must have one subgraph, one input and one output")
    T = m.tensors
    ops = list(m.operators)
    spec = FrontendSpec()
    k = 0

    def take(name, label_hint=None):
        nonlocal k
        if k >= len(ops):
            raise ValueError(f"the model ends where {name} was expected")
        op = ops[k]
        if op.op != name:
            raise ValueError(f"operator {op.index} ({op.op}): expected {name}{label_hint or ''}")
        k += 1
        return op, f"operator {op.index} ({op.op})"

    def follows(op, prev, label, slot=0):
        if op.inputs[slot] != prev:
            raise ValueError(f"{label}: does not read the previous operator's output")

    op, label = take("CUSTOM:SignalWindow")
    if op.inputs[0] != m.inputs[0]:
        raise ValueError(f"{label}: does not read the model's input")
    if T[m.inputs[0]].type != fb.INT16:
        raise ValueError(f"{label}: the model's input is {T[m.inputs[0]].type_name}, not int16")
    spec.window = _const(T, op.inputs[1], label, "window", fb.INT16).astype(int).tolist()
    if int(np.prod(T[m.inputs[0]].shape)) != len(spec.window):
        raise ValueError(f"{label}: the input holds {int(np.prod(T[m.inputs[0]].shape))} samples, "
                         f"the window {len(spec.window)}; one frame per call is supported")
    spec.window_shift = int(op.options["shift"])
    x = op.outputs[0]

    if ops[k].op == "RESHAPE":
        op, label = take("RESHAPE")
        follows(op, x, label)
        x = op.outputs[0]

    op, label = take("CUSTOM:SignalFftAutoScale")
    follows(op, x, label)
    x, scale_bits = op.outputs[0], op.outputs[1]

    op, label = take("CUSTOM:SignalRfft")
    follows(op, x, label)
    if int(op.options.get("T", fb.INT16)) != fb.INT16:
        raise ValueError(f"{label}: only the int16 FFT is supported")
    n = int(op.options["fft_length"])
    if n < 4 or n & (n - 1) or n < spec.window_size:
        raise ValueError(f"{label}: fft_length {n} must be a power of two, at least 4 and the window size")
    spec.fft_length = n
    x = op.outputs[0]

    op, label = take("CUSTOM:SignalEnergy")
    follows(op, x, label)
    spec.energy_start, spec.energy_end = int(op.options["start_index"]), int(op.options["end_index"])
    bins = n // 2 + 1
    if not 0 <= spec.energy_start <= spec.energy_end <= bins:
        raise ValueError(f"{label}: energy range [{spec.energy_start}, {spec.energy_end}) is outside {bins} bins")
    x = op.outputs[0]
    zeroed = False

    # micro_speech's graph zeroes the bins outside the energy range (TFLM's
    # Energy kernel leaves them unwritten): CAST, STRIDED_SLICE [start:end],
    # CONCATENATION with zeros either side, CAST.
    if ops[k].op == "CAST":
        cast, l1 = take("CAST")
        follows(cast, x, l1)
        sl, l2 = take("STRIDED_SLICE")
        follows(sl, cast.outputs[0], l2)
        begin = _const(T, sl.inputs[1], l2, "begin", scalar=True)
        end = _const(T, sl.inputs[2], l2, "end", scalar=True)
        step = _const(T, sl.inputs[3], l2, "strides", scalar=True)
        if (begin, end, step) != (spec.energy_start, spec.energy_end, 1) or any(
                sl.options.get(f, 0) for f in ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask",
                                                "shrink_axis_mask")):
            raise ValueError(f"{l2}: keeps [{begin}:{end}:{step}], not the energy range "
                             f"[{spec.energy_start}:{spec.energy_end}]")
        cat, l3 = take("CONCATENATION")
        if len(cat.inputs) != 3 or cat.inputs[1] != sl.outputs[0]:
            raise ValueError(f"{l3}: expected zeros, the kept bins and zeros")
        head = _const(T, cat.inputs[0], l3, "leading zeros")
        tail = _const(T, cat.inputs[2], l3, "trailing zeros")
        if head.size != spec.energy_start or tail.size != bins - spec.energy_end or head.any() or tail.any():
            raise ValueError(f"{l3}: does not restore the {bins} bins with zeros outside the energy range")
        back, l4 = take("CAST")
        follows(back, cat.outputs[0], l4)
        x = back.outputs[0]
        zeroed = True

    op, label = take("CUSTOM:SignalFilterBank")
    follows(op, x, label)
    c = int(op.options["num_channels"])
    names = ("weights", "unweights", "frequency_starts", "weight_starts", "widths")
    tables = [_const(T, op.inputs[1 + i], label, names[i], fb.INT16).astype(int).tolist() for i in range(5)]
    spec.fb = dict(zip(names, tables), num_channels=c)
    for name in names[2:]:
        if len(spec.fb[name]) != c + 1:
            raise ValueError(f"{label}: {name} has {len(spec.fb[name])} entries, not num_channels + 1 = {c + 1}")
    for ch in range(c + 1):
        f0, w0, width = spec.fb["frequency_starts"][ch], spec.fb["weight_starts"][ch], spec.fb["widths"][ch]
        if width < 0 or f0 < 0 or w0 < 0 or f0 + width > bins or w0 + width > min(len(tables[0]), len(tables[1])):
            raise ValueError(f"{label}: channel entry {ch} reads outside the spectrum or the weight tables")
        if not zeroed and width and (f0 < spec.energy_start or f0 + width > spec.energy_end):
            raise ValueError(f"{label}: channel entry {ch} reads bins outside the energy range, which TFLite "
                             "Micro leaves unwritten; zero them in the graph")
    x = op.outputs[0]

    op, label = take("CUSTOM:SignalFilterBankSquareRoot")
    follows(op, x, label)
    if op.inputs[1] != scale_bits:
        raise ValueError(f"{label}: its shift is not SignalFftAutoScale's scale")
    x = op.outputs[0]

    op, label = take("CUSTOM:SignalFilterBankSpectralSubtraction")
    follows(op, x, label)
    o = op.options
    if int(o["num_channels"]) != c:
        raise ValueError(f"{label}: num_channels {o['num_channels']} differs from the filter bank's {c}")
    spec.noise = {key: int(o[key]) for key in ("smoothing", "one_minus_smoothing", "alternate_smoothing",
                                                "alternate_one_minus_smoothing", "min_signal_remaining",
                                                "smoothing_bits", "spectral_subtraction_bits")}
    spec.noise["clamping"] = bool(o["clamping"])
    x, noise = op.outputs[0], op.outputs[1]

    op, label = take("CUSTOM:SignalPCAN")
    if op.inputs[0] != x or op.inputs[1] != noise:
        raise ValueError(f"{label}: does not read the noise-reduced channels and the noise estimate")
    spec.pcan_lut = _const(T, op.inputs[2], label, "gain table", fb.INT16).astype(int).tolist()
    if len(spec.pcan_lut) < 4 * 32 - 3:
        raise ValueError(f"{label}: the gain table has {len(spec.pcan_lut)} entries, fewer than 125")
    spec.pcan_snr_shift = int(op.options["snr_shift"])
    x = op.outputs[0]

    op, label = take("CUSTOM:SignalFilterBankLog")
    follows(op, x, label)
    spec.log_correction_bits = int(op.options["input_correction_bits"])
    spec.log_output_scale = int(op.options["output_scale"])
    x = op.outputs[0]

    if k < len(ops):
        # int8 output: CAST, MUL, ADD, DIV, ADD, MINIMUM, MAXIMUM, CAST.
        consts = []
        for name in ("CAST", "MUL", "ADD", "DIV", "ADD", "MINIMUM", "MAXIMUM", "CAST"):
            op, label = take(name, " (the int8 output mapping: CAST, MUL, ADD, DIV, ADD, MINIMUM, MAXIMUM, CAST)")
            follows(op, x, label)
            if name != "CAST":
                if op.options.get("fused_activation_function", 0):
                    raise ValueError(f"{label}: a fused activation is not supported")
                consts.append(_const(T, op.inputs[1], label, "constant", fb.INT32, scalar=True))
            x = op.outputs[0]
        if T[x].type != fb.INT8:
            raise ValueError(f"{label}: the output is {T[x].type_name}, not int8")
        mul, add, div, offset, high, low = consts
        if div <= 0 or low > high:
            raise ValueError("the int8 output mapping needs a positive divisor and a low bound below the high one")
        spec.int8_output = (mul, add, div, offset, low, high)
    if k != len(ops) or x != m.outputs[0]:
        raise ValueError(f"operator {ops[k].index if k < len(ops) else '?'} follows the supported chain")
    return spec


def _array(name: str, ctype: str, values: list) -> str:
    rows = [", ".join(str(int(v)) for v in values[i:i + 16]) for i in range(0, len(values), 16)]
    body = ",\n        ".join(rows)
    return f"    static const {ctype} {name}[{len(values)}] = {{\n        {body}}};\n"


def emit_frontend_header(spec: FrontendSpec, namespace: str, source: str = "", include_dir: str = "") -> str:
    tw, sup = kiss_twiddles(spec.fft_length)
    noise = spec.noise
    out = spec.int8_output or (1, 0, 1, 0, -128, 127)
    f = spec.fb
    lines = [
        "/*",
        f" * Generated by {GENERATOR} from {os.path.basename(source) or 'a TFLite Micro audio preprocessor'}.",
        " * The front end gives TFLite Micro's features bit for bit; regenerate rather than edit.",
        " */",
        "#pragma once",
        "",
        f"#include <{include_dir}/qmicrofrontend.hpp>" if include_dir else '#include "qmicrofrontend.hpp"',
        "",
        f"namespace {namespace} {{",
        "",
        f"    constexpr std::size_t kFrontendWindowSize = {spec.window_size};",
        f"    constexpr std::size_t kFrontendFftLength  = {spec.fft_length};",
        f"    constexpr std::size_t kFrontendChannels   = {spec.channels};",
        f"    constexpr bool kFrontendInt8Output = {'true' if spec.int8_output else 'false'};",
        "",
        "    typedef tinymind::QMicroFrontend<kFrontendWindowSize, kFrontendFftLength, kFrontendChannels> Frontend;",
        "",
    ]
    text = "\n".join(lines) + "\n"
    text += _array("kFrontendWindow", "int16_t", spec.window)
    text += _array("kFrontendTwiddles", "int16_t", tw)
    text += _array("kFrontendSuperTwiddles", "int16_t", sup)
    for key, name in (("weights", "kFrontendWeights"), ("unweights", "kFrontendUnweights"),
                      ("frequency_starts", "kFrontendFrequencyStarts"), ("weight_starts", "kFrontendWeightStarts"),
                      ("widths", "kFrontendWidths")):
        text += _array(name, "int16_t", f[key])
    text += _array("kFrontendPcanGainTable", "int16_t", spec.pcan_lut)
    text += f"""
    static const tinymind::QMicroFrontendConfig kFrontendConfig = {{
        kFrontendWindow, {spec.window_shift},
        kFrontendTwiddles, kFrontendSuperTwiddles,
        {spec.energy_start}u, {spec.energy_end}u,
        {{ {spec.channels}u, kFrontendWeights, kFrontendUnweights, kFrontendFrequencyStarts, kFrontendWeightStarts,
          kFrontendWidths }},
        {{ {noise['smoothing']}u, {noise['one_minus_smoothing']}u, {noise['alternate_smoothing']}u,
          {noise['alternate_one_minus_smoothing']}u, {noise['min_signal_remaining']}u, {noise['smoothing_bits']},
          {noise['spectral_subtraction_bits']}, {'true' if noise['clamping'] else 'false'} }},
        kFrontendPcanGainTable, {spec.pcan_snr_shift},
        {spec.log_correction_bits}, {spec.log_output_scale}u,
        {{ {out[0]}, {out[1]}, {out[2]}, {out[3]}, {out[4]}, {out[5]} }}
    }};

}} // namespace {namespace}
"""
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("model", help="TFLite Micro audio preprocessor (.tflite)")
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--out", required=True, help="header to write")
    ap.add_argument("--include-dir", default="", metavar="DIR",
                    help="include the library's header as <DIR/qmicrofrontend.hpp>, for example 'tinymind'")
    args = ap.parse_args(argv)
    spec = parse_frontend(args.model)
    with open(args.out, "w") as fh:
        fh.write(emit_frontend_header(spec, args.namespace, args.model, args.include_dir))
    print(f"window {spec.window_size}, FFT {spec.fft_length}, {spec.channels} channels, "
          f"{'int8' if spec.int8_output else 'int16'} output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
