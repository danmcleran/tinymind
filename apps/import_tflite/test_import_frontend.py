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

Tests for tinymind_import_frontend.py and cpp/qmicrofrontend.hpp: an audio
preprocessor model of TFLite Micro's signal library, imported and compiled
into QMicroFrontend, must give TFLite Micro's features bit for bit on every
frame of a stream, the noise estimate carried from frame to frame and cleared
by reset().

The models are built here, operator by operator, so the chain's parameters
can be varied: micro_speech's own (a 480-sample window, a 512-point FFT of
radix-4 stages only, 40 channels, int8 output); a 256-point FFT, whose
128-point complex FFT ends in a radix-2 stage, with int16 output and the
noise estimate clamped; and 64- and 1024-point FFTs with odd window shifts,
random gain tables and windows above 1.0, so the int16 saturation and
wrap-around paths run. With TINYMIND_TFLM_DIR set to a TFLite Micro
checkout, micro_speech's audio_preprocessor_int8.tflite is checked too, on
its four bundled recordings.

    make test-frontend PY=.venv/bin/python
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import tinymind_import_frontend as tf_frontend  # noqa: E402

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import flatbuffers
    from flatbuffers import flexbuffers
    from tensorflow.lite.python import schema_py_generated as schema
    from tflite_micro.python.tflite_micro import runtime as tflm_runtime
    HAVE_STACK = True
except ImportError:  # pragma: no cover - exercised only without the deps
    HAVE_STACK = False

GXX = shutil.which("g++")
UINT32, UINT64 = 15, 12

DRIVER = r"""
#include <cstdio>
#include <cstdint>
#include "frontend.hpp"
using namespace fe_test;
int main()
{
    static Frontend fe;
    fe.init(kFrontendConfig);
    static int16_t frame[kFrontendWindowSize];
    for (;;)
    {
        uint8_t cmd;
        if (std::fread(&cmd, 1, 1, stdin) != 1)
        {
            break;
        }
        if (cmd == 'R')
        {
            fe.reset();
            continue;
        }
        if (std::fread(frame, sizeof(int16_t), kFrontendWindowSize, stdin) != kFrontendWindowSize)
        {
            return 2;
        }
        if (kFrontendInt8Output)
        {
            int8_t out[kFrontendChannels];
            fe.process(frame, out);
            std::fwrite(out, 1, kFrontendChannels, stdout);
        }
        else
        {
            int16_t out[kFrontendChannels];
            fe.processLog(frame, out);
            std::fwrite(out, sizeof(int16_t), kFrontendChannels, stdout);
        }
    }
    return 0;
}
"""


# ----------------------------------------------------------------------------
# Tables, as TFLite Micro's Python ops compute them.
# ----------------------------------------------------------------------------


def hann_window(n, shift):
    i = np.arange(n)
    return np.round((0.5 - 0.5 * np.cos(2 * np.pi / n * (i + 0.5))) * (1 << shift)).astype(np.int16)


def pcan_gain_table(strength=0.95, offset=80.0, input_bits=7, gain_bits=21):
    """TFLite Micro's wide_dynamic_func_lut (125 entries)."""
    def gain(x):
        g = np.float32(1 << gain_bits) * np.power(np.float32(x) / np.float32(1 << input_bits) + np.float32(offset),
                                                  np.float32(-strength), dtype=np.float32)
        return 32767 if g > 32767 else int(np.float32(g) + np.float32(0.5))

    lut = [0] * 126
    lut[0], lut[1] = gain(0), gain(1)
    for interval in range(2, 33):
        x0 = 1 << (interval - 1)
        x1 = x0 + (x0 >> 1)
        x2 = x0 + (x0 - 1) if interval == 32 else 2 * x0
        y0, y1, y2 = gain(x0), gain(x1), gain(x2)
        a1 = 4 * (y1 - y0) - (y2 - y0)
        a2 = (y2 - y0) - a1
        b = 4 * interval - 6
        lut[b:b + 4] = [y0, ((a1 + 32768) & 0xFFFF) - 32768, ((a2 + 32768) & 0xFFFF) - 32768, 0]
    return lut[:125]


def filter_bank_tables(start, end, channels, rng=None, zero_width=()):
    """A valid filter bank over spectrum bins [start, end): channel entry c
    (0..channels) covers a run of bins, weights rising from 0 to 4096 and
    unweights their complement, as TFLite Micro's tables are laid out
    (with some entries given width 0 when zero_width names them)."""
    edges = np.linspace(start, end, channels + 2).astype(int)
    freq, wstart, width, weights, unweights = [], [], [], [], []
    for c in range(channels + 1):
        w = 0 if c in zero_width else int(edges[c + 1] - edges[c])
        freq.append(int(edges[c]))
        wstart.append(len(weights))
        width.append(w)
        for j in range(w):
            v = int(4096 * (j + 1) / (w + 1))
            if rng is not None:
                v = int(rng.integers(0, 4097))
            weights.append(v)
            unweights.append(4096 - v)
        weights += [0] * ((-len(weights)) % 4)
        unweights += [0] * ((-len(unweights)) % 4)
    return dict(weights=weights, unweights=unweights, frequency_starts=freq, weight_starts=wstart, widths=width)


MICRO_SPEECH_NOISE = dict(alternate_one_minus_smoothing=15401, alternate_smoothing=983, clamping=False,
                          min_signal_remaining=819, one_minus_smoothing=15975, smoothing=409, smoothing_bits=10,
                          spectral_subtraction_bits=14)


# ----------------------------------------------------------------------------
# A preprocessor model, operator by operator.
# ----------------------------------------------------------------------------


def build_frontend_model(window, shift, fft_length, start, end, fb_tables, noise, lut, snr_shift=6,
                         correction_bits=3, output_scale=64, int8_tail=(256, 333, 666, -128, 127, -128),
                         zero_outside=True, input_shape=None):
    m = schema.ModelT()
    m.version = 3
    m.buffers = [schema.BufferT()]
    sg = schema.SubGraphT()
    sg.tensors, sg.operators = [], []
    m.operatorCodes = []

    def tensor(name, shape, ttype, data=None):
        b = schema.BufferT()
        if data is not None:
            b.data = list(np.frombuffer(np.ascontiguousarray(data).tobytes(), np.uint8))
        m.buffers.append(b)
        t = schema.TensorT()
        t.name, t.shape, t.type, t.buffer = name.encode(), list(shape), ttype, len(m.buffers) - 1
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def opcode(builtin, custom=None):
        for k, oc in enumerate(m.operatorCodes):
            if oc.builtinCode == builtin and (custom is None or oc.customCode == custom.encode()):
                return k
        oc = schema.OperatorCodeT()
        oc.builtinCode, oc.deprecatedBuiltinCode, oc.version = builtin, min(builtin, 127), 1
        if custom is not None:
            oc.customCode = custom.encode()
        m.operatorCodes.append(oc)
        return len(m.operatorCodes) - 1

    def op(builtin, inputs, outputs, custom=None, options=None, opt_type=None, opt=None):
        o = schema.OperatorT()
        o.opcodeIndex = opcode(builtin, custom)
        o.inputs, o.outputs = list(inputs), list(outputs)
        if custom is not None:
            fbb = flexbuffers.Builder()
            with fbb.Map():
                for k, v in (options or {}).items():
                    if isinstance(v, bool):
                        fbb.Bool(k, v)
                    else:
                        fbb.Int(k, int(v))
            o.customOptions = list(fbb.Finish())
            o.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
        if opt_type is not None:
            o.builtinOptionsType, o.builtinOptions = opt_type, opt
        sg.operators.append(o)

    B = schema.BuiltinOperator
    T = schema.TensorType
    W = len(window)
    C = len(fb_tables["frequency_starts"]) - 1
    bins = fft_length // 2 + 1
    x = tensor("audio_frame", input_shape or (1, W), T.INT16)
    sg.inputs = [x]
    y = tensor("window_out", input_shape or (1, W), T.INT16)
    op(B.CUSTOM, [x, tensor("window", (W,), T.INT16, np.asarray(window, np.int16))], [y], "SignalWindow",
       dict(shift=shift))
    r = tensor("reshape", (W,), T.INT16)
    rs = schema.ReshapeOptionsT()
    rs.newShape = [W]
    op(B.RESHAPE, [y, tensor("shape", (1,), T.INT32, np.array([W], np.int32))], [r],
       opt_type=schema.BuiltinOptions.ReshapeOptions, opt=rs)
    a, sb = tensor("scaled", (W,), T.INT16), tensor("scale_bits", (), T.INT32)
    op(B.CUSTOM, [r], [a, sb], "SignalFftAutoScale", {})
    f = tensor("rfft", (2 * bins,), T.INT16)
    op(B.CUSTOM, [a], [f], "SignalRfft", dict(T=T.INT16, fft_length=fft_length))
    e = tensor("energy", (bins,), UINT32)
    op(B.CUSTOM, [f], [e], "SignalEnergy", dict(end_index=end, start_index=start))
    if zero_outside:
        c1 = tensor("cast", (bins,), T.INT32)
        op(B.CAST, [e], [c1])
        sl = tensor("slice", (end - start,), T.INT32)
        so = schema.StridedSliceOptionsT()
        op(B.STRIDED_SLICE, [c1, tensor("b", (1,), T.INT32, np.array([start], np.int32)),
                             tensor("e", (1,), T.INT32, np.array([end], np.int32)),
                             tensor("s", (1,), T.INT32, np.array([1], np.int32))], [sl],
           opt_type=schema.BuiltinOptions.StridedSliceOptions, opt=so)
        cat = tensor("concat", (bins,), T.INT32)
        co = schema.ConcatenationOptionsT()
        co.axis = 0
        op(B.CONCATENATION, [tensor("z0", (start,), T.INT32, np.zeros(start, np.int32)), sl,
                             tensor("z1", (bins - end,), T.INT32, np.zeros(bins - end, np.int32))], [cat],
           opt_type=schema.BuiltinOptions.ConcatenationOptions, opt=co)
        e = tensor("cast_back", (bins,), UINT32)
        op(B.CAST, [cat], [e])
    fbo = tensor("filter_bank", (C,), UINT64)
    tabs = [tensor(k, (len(fb_tables[k]),), T.INT16, np.asarray(fb_tables[k], np.int16))
            for k in ("weights", "unweights", "frequency_starts", "weight_starts", "widths")]
    op(B.CUSTOM, [e] + tabs, [fbo], "SignalFilterBank", dict(num_channels=C))
    sq = tensor("sqrt", (C,), UINT32)
    op(B.CUSTOM, [fbo, sb], [sq], "SignalFilterBankSquareRoot", {})
    ss, ne = tensor("reduced", (C,), UINT32), tensor("noise", (C,), UINT32)
    op(B.CUSTOM, [sq], [ss, ne], "SignalFilterBankSpectralSubtraction", dict(noise, num_channels=C))
    pc = tensor("pcan", (C,), UINT32)
    op(B.CUSTOM, [ss, ne, tensor("lut", (len(lut),), T.INT16, np.asarray(lut, np.int16))], [pc], "SignalPCAN",
       dict(snr_shift=snr_shift))
    lg = tensor("log", (C,), T.INT16)
    op(B.CUSTOM, [pc], [lg], "SignalFilterBankLog", dict(input_correction_bits=correction_bits,
                                                         output_scale=output_scale))
    out = lg
    if int8_tail is not None:
        mul, add, div, offset, high, low = int8_tail
        v = tensor("v", (C,), T.INT32)
        op(B.CAST, [lg], [v])
        for name, builtin, k, ot, oo in (
                ("mul", B.MUL, mul, schema.BuiltinOptions.MulOptions, schema.MulOptionsT()),
                ("add", B.ADD, add, schema.BuiltinOptions.AddOptions, schema.AddOptionsT()),
                ("div", B.DIV, div, schema.BuiltinOptions.DivOptions, schema.DivOptionsT()),
                ("offset", B.ADD, offset, schema.BuiltinOptions.AddOptions, schema.AddOptionsT()),
                ("min", B.MINIMUM, high, None, None),
                ("max", B.MAXIMUM, low, None, None)):
            w = tensor(name, (C,), T.INT32)
            op(builtin, [v, tensor(name + "_c", (), T.INT32, np.array(k, np.int32))], [w], opt_type=ot, opt=oo)
            v = w
        out = tensor("features", (C,), T.INT8)
        op(B.CAST, [v], [out])
    sg.outputs = [out]
    m.subgraphs = [sg]
    b = flatbuffers.Builder(1 << 16)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def micro_speech_like(**over):
    args = dict(window=hann_window(480, 12), shift=12, fft_length=512, start=5, end=241,
                fb_tables=filter_bank_tables(5, 241, 40), noise=MICRO_SPEECH_NOISE, lut=pcan_gain_table())
    args.update(over)
    return build_frontend_model(**args)


# ----------------------------------------------------------------------------
# Streams and the comparison.
# ----------------------------------------------------------------------------


def test_frames(n, rng, count=120):
    """Silence, quiet and loud noise, tones, full-scale and -32768 frames
    (which trip TFLite Micro's largest-magnitude search), then random frames
    at random levels."""
    t = np.arange(n)
    frames = [np.zeros(n)]
    for a in (1, 3, 30, 300, 3000, 20000, 32767):
        frames += [rng.normal(0, a, n) for _ in range(3)]
    for f in (50, 440, 1000, 3000, 7000):
        for a in (100, 10000, 32767):
            frames.append(a * np.sin(2 * np.pi * f * t / 16000))
    frames += [np.full(n, -32768), np.full(n, 32767), np.zeros(n)]
    x = rng.integers(-32768, 32768, n)
    x[n // 3] = -32768
    frames.append(x)
    for _ in range(count):
        frames.append(rng.integers(-32768, 32768, n) >> int(rng.integers(0, 16)))
    return [np.clip(np.asarray(f), -32768, 32767).astype(np.int16) for f in frames]


def wav_frames(path, n, stride=320):
    with wave.open(path) as w:
        d = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return [d[s:s + n].copy() for s in range(0, len(d) - n + 1, stride)]


class FrontendCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tinymind_frontend_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def compile(self, blob, tag):
        d = os.path.join(self.tmp, tag)
        os.makedirs(d, exist_ok=True)
        spec = tf_frontend.parse_frontend(blob)
        with open(os.path.join(d, "frontend.hpp"), "w") as fh:
            fh.write(tf_frontend.emit_frontend_header(spec, "fe_test", tag + ".tflite"))
        plain = tf_frontend.emit_frontend_header(spec, "fe_test", tag + ".tflite").splitlines()
        prefixed = tf_frontend.emit_frontend_header(spec, "fe_test", tag + ".tflite", "tinymind").splitlines()
        self.assertEqual([(a, b) for a, b in zip(plain, prefixed) if a != b],
                         [('#include "qmicrofrontend.hpp"', "#include <tinymind/qmicrofrontend.hpp>")])
        with open(os.path.join(d, "driver.cpp"), "w") as fh:
            fh.write(DRIVER)
        exe = os.path.join(d, "driver")
        subprocess.run([GXX, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                        "-I", d, "-I", os.path.join(REPO, "cpp"), os.path.join(d, "driver.cpp"), "-o", exe],
                       check=True)
        return spec, exe

    def check_stream(self, blob, tag, frames, resets=()):
        """Every frame, with reset() before the frames named in resets,
        equals TFLite Micro's."""
        spec, exe = self.compile(blob, tag)
        it = tflm_runtime.Interpreter.from_bytes(blob)
        shape = it.get_input_details(0)["shape"]
        ref, stdin = [], b""
        for k, f in enumerate(frames):
            if k in resets:
                it.reset()
                stdin += b"R"
            it.set_input(f.reshape(shape), 0)
            it.invoke()
            ref.append(np.array(it.get_output(0)).ravel())
            stdin += b"F" + f.tobytes()
        out = subprocess.run([exe], input=stdin, capture_output=True, check=True).stdout
        mine = np.frombuffer(out, np.int8 if spec.int8_output else np.int16).reshape(len(frames), spec.channels)
        ref = np.array(ref)
        bad = np.argwhere(mine != ref)
        self.assertEqual(len(bad), 0, f"{tag}: {len(bad)} of {ref.size} features differ from TFLite Micro, first at "
                                      f"frame {bad[0][0] if len(bad) else -1}")
        # The stream must not be trivially constant: the test frames reach
        # many feature values.
        self.assertGreater(len(np.unique(ref)), 20)
        return mine


@unittest.skipUnless(HAVE_STACK and GXX, "needs tensorflow, tflite-micro and g++")
class MatchesTfliteMicro(FrontendCase):

    def test_micro_speech_configuration(self):
        """micro_speech's parameters: 480-sample window, 512-point FFT
        (radix-4 stages only), 40 channels, int8 output; reset mid-stream."""
        rng = np.random.default_rng(1)
        frames = test_frames(480, rng)
        self.check_stream(micro_speech_like(), "micro_speech_like", frames, resets=(60,))

    def test_radix2_stage_int16_output_and_clamping(self):
        """A 256-point FFT (its 128-point complex FFT ends in a radix-2
        stage), int16 output, the noise estimate clamped, other smoothing."""
        rng = np.random.default_rng(2)
        noise = dict(MICRO_SPEECH_NOISE, clamping=True, smoothing=2000, one_minus_smoothing=14384,
                     alternate_smoothing=100, alternate_one_minus_smoothing=16284, min_signal_remaining=3000)
        blob = build_frontend_model(window=hann_window(200, 14), shift=14, fft_length=256, start=3, end=120,
                                    fb_tables=filter_bank_tables(3, 120, 20, zero_width=(0, 7)), noise=noise,
                                    lut=pcan_gain_table(0.8, 40.0, 8, 22), snr_shift=7, correction_bits=2,
                                    output_scale=100, int8_tail=None)
        self.check_stream(blob, "fft256", test_frames(200, rng), resets=(5, 90))

    def test_small_and_large_ffts_with_saturating_windows(self):
        """64- and 1024-point FFTs, windows above 1.0 (the window's int16
        saturation), random filter bank weights and a random gain table."""
        rng = np.random.default_rng(3)
        for fft, w, ch in ((64, 64, 8), (1024, 1000, 64)):
            window = rng.integers(0, 32767, w).astype(np.int16)
            lut = rng.integers(-32768, 32768, 125).astype(np.int16)
            blob = build_frontend_model(window=window, shift=11, fft_length=fft, start=1, end=fft // 2 + 1,
                                        fb_tables=filter_bank_tables(1, fft // 2 + 1, ch, rng=rng),
                                        noise=MICRO_SPEECH_NOISE, lut=lut, snr_shift=5, correction_bits=4,
                                        output_scale=50, int8_tail=(300, 100, 500, -100, 127, -128),
                                        zero_outside=False)
            self.check_stream(blob, f"fft{fft}", test_frames(w, rng, count=80))

    def test_bins_outside_the_energy_range_read_as_zero(self):
        """Channels that reach past the energy range read the zeros the
        graph puts there (TFLite Micro's Energy kernel leaves those bins
        unwritten)."""
        rng = np.random.default_rng(5)
        blob = micro_speech_like(start=20, end=200, fb_tables=filter_bank_tables(2, 250, 40))
        self.check_stream(blob, "zeroed_bins", test_frames(480, rng, count=40))

    def test_micro_speech_preprocessor_model(self):
        """TFLite Micro's own audio_preprocessor_int8.tflite on its four
        recordings (yes, no, silence, noise) and the test frames."""
        root = os.environ.get("TINYMIND_TFLM_DIR")
        if not root:
            self.skipTest("set TINYMIND_TFLM_DIR to a TFLite Micro checkout")
        ex = os.path.join(root, "tensorflow", "lite", "micro", "examples", "micro_speech")
        blob = open(os.path.join(ex, "models", "audio_preprocessor_int8.tflite"), "rb").read()
        frames = []
        for name in ("yes", "no", "silence", "noise"):
            frames += wav_frames(os.path.join(ex, "testdata", f"{name}_1000ms.wav"), 480)
        frames += test_frames(480, np.random.default_rng(4))
        self.check_stream(blob, "micro_speech", frames, resets=(49, 98, 147))


@unittest.skipUnless(HAVE_STACK, "needs tensorflow")
class Refusals(unittest.TestCase):

    def assertRefused(self, blob, text):
        with self.assertRaises(ValueError) as cm:
            tf_frontend.parse_frontend(blob)
        self.assertIn(text, str(cm.exception))

    def test_energy_range_and_zeroed_bins_must_agree(self):
        blob = micro_speech_like()
        m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
        sg = m.subgraphs[0]
        for o in sg.operators:
            if m.operatorCodes[o.opcodeIndex].builtinCode == schema.BuiltinOperator.STRIDED_SLICE:
                buf = m.buffers[sg.tensors[o.inputs[1]].buffer]
                buf.data = list(np.frombuffer(np.array([6], np.int32).tobytes(), np.uint8))
        b = flatbuffers.Builder(1 << 16)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        self.assertRefused(bytes(b.Output()), "not the energy range")

    def test_unwritten_bins_are_refused(self):
        """Without the zeroing, a channel that reads a bin TFLite Micro
        never writes is refused."""
        blob = micro_speech_like(fb_tables=filter_bank_tables(2, 241, 40), zero_outside=False)
        self.assertRefused(blob, "outside the energy range")

    def test_other_operators_are_refused(self):
        blob = micro_speech_like(int8_tail=(256, 333, 666, -128, 127, -128))
        m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(blob, 0))
        for oc in m.operatorCodes:
            if oc.customCode == b"SignalPCAN":
                oc.customCode = b"SignalSomethingElse"
        b = flatbuffers.Builder(1 << 16)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        self.assertRefused(bytes(b.Output()), "expected CUSTOM:SignalPCAN")


class Twiddles(unittest.TestCase):

    def test_kissfft_twiddles(self):
        """The importer's twiddles are kissfft's kf_cexp values: the
        quarter-turn entries are exact, and every value is within 0.5 of
        32767 cos / sin."""
        tw, sup = tf_frontend.kiss_twiddles(512)
        self.assertEqual(len(tw), 512)
        self.assertEqual(len(sup), 256)
        self.assertEqual(tw[:2], [32767, 0])
        self.assertEqual(tw[2 * 64:2 * 64 + 2], [0, -32767])
        for i in range(256):
            ph = -2 * math.pi * i / 256
            self.assertLessEqual(abs(tw[2 * i] - 32767 * math.cos(ph)), 0.5)
            self.assertLessEqual(abs(tw[2 * i + 1] - 32767 * math.sin(ph)), 0.5)


if __name__ == "__main__":
    unittest.main()
