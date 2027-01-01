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

"""Turn results/raw_<LEVEL>.txt into results/REPORT.md (F411, the default),
results/raw_l031_<LEVEL>.txt into results/REPORT_l031.md with `report.py l031`,
results/raw_mlperf_<LEVEL>.txt (SUITE=mlperf) into results/REPORT_mlperf.md
with `report.py mlperf`, or results/raw_person_<LEVEL>.txt (SUITE=person) into
results/REPORT_person.md with `report.py person`. `report.py h753`,
`report.py h753-mlperf` and `report.py h753-person` do the same for the
NUCLEO-H753ZI's results/raw_h753_*.txt. `ecg`, `l031-ecg` and `h753-ecg` are
SUITE=ecg on the three boards.

flash = image flash - baseline image flash - embedded test-set bytes
ram   = (.data+.bss - baseline) + (peak stack - baseline peak stack)

Images that do not fit the board (`make fit`) get flash and static RAM from
their unbounded link and no cycles; their RAM excludes stack, so it is a floor.
"""
import subprocess
import sys

BOARDS = {
    "f411": {"raw": "results/raw_{lv}.txt", "build": "build/{lv}", "mhz": 100, "out": "results/REPORT.md"},
    "l031": {"raw": "results/raw_l031_{lv}.txt", "build": "build/l031/{lv}", "mhz": 32, "out": "results/REPORT_l031.md"},
    "mlperf": {"raw": "results/raw_mlperf_{lv}.txt", "build": "build/mlperf/{lv}", "mhz": 100,
               "out": "results/REPORT_mlperf.md"},
    "person": {"raw": "results/raw_person_{lv}.txt", "build": "build/person/{lv}", "mhz": 100,
               "out": "results/REPORT_person.md"},
    "eeg": {"raw": "results/raw_eeg_{lv}.txt", "build": "build/eeg/{lv}", "mhz": 100, "out": "results/REPORT_eeg.md"},
    "ecg": {"raw": "results/raw_ecg_{lv}.txt", "build": "build/ecg/{lv}", "mhz": 100, "out": "results/REPORT_ecg.md"},
    "l031-ecg": {"raw": "results/raw_l031_ecg_{lv}.txt", "build": "build/l031/ecg/{lv}", "mhz": 32,
                 "out": "results/REPORT_l031_ecg.md"},
    "h753-ecg": {"raw": "results/raw_h753_ecg_{lv}.txt", "build": "build/h753/ecg/{lv}", "mhz": 400,
                 "out": "results/REPORT_h753_ecg.md"},
    "h753": {"raw": "results/raw_h753_{lv}.txt", "build": "build/h753/{lv}", "mhz": 400,
             "out": "results/REPORT_h753.md"},
    "h753-mlperf": {"raw": "results/raw_h753_mlperf_{lv}.txt", "build": "build/h753/mlperf/{lv}", "mhz": 400,
                    "out": "results/REPORT_h753_mlperf.md"},
    "h753-person": {"raw": "results/raw_h753_person_{lv}.txt", "build": "build/h753/person/{lv}", "mhz": 400,
                    "out": "results/REPORT_h753_person.md"},
    "h753-eeg": {"raw": "results/raw_h753_eeg_{lv}.txt", "build": "build/h753/eeg/{lv}", "mhz": 400,
                 "out": "results/REPORT_h753_eeg.md"},
}
BOARD = BOARDS[sys.argv[1] if len(sys.argv) > 1 else "f411"]
PERSON = BOARD["out"].endswith("_person.md")
EEG = BOARD["out"].endswith("_eeg.md")
ECG = BOARD["out"].endswith("_ecg.md")
# These suites run imported .tflite graphs, whose per-layer tables line up the same way.
MLPERF = BOARD["out"].endswith("_mlperf.md") or PERSON or EEG or ECG
LEVELS = ["O2", "O3"]
TEST_SYMS = ("mlp_test_x_i8", "mlp_test_x_f32", "mlp_test_y", "kws_test_x_i8", "kws_test_x_f32",
             "rf_test_x_i8", "rf_test_y", "mlperf_kws_test_x_i8", "mlperf_ic_test_x_i8",
             "mlperf_sww_test_x_i8", "mlperf_sww_frames_i8", "person_test_x_i8", "eegnet::kInput", "eegnet::kLabel",
             "ecg_bench::kInput", "ecg_reference::kLabel")


def parse(level):
    recs, sizes, cur = {}, {}, None
    for line in open(BOARD["raw"].format(lv=level)):
        line = line.strip()
        if line.startswith("size "):
            kv = dict(p.split("=") for p in line.split()[1:])
            sizes[kv["image"]] = (int(kv["flash"]), int(kv["ram"]), kv.get("fits", "yes") == "yes")
        elif line.startswith("image="):
            cur = line.split("=", 1)[1]
            recs[cur] = {"layers": []}
        elif cur and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            if k.startswith("layer."):
                _, idx, tag = k.split(".", 2)
                recs[cur]["layers"].append((tag, int(v)))
            else:
                recs[cur][k] = v
    return recs, sizes


def test_bytes(elf):
    out = subprocess.run(["arm-none-eabi-nm", "-S", "-C", elf], capture_output=True, text=True).stdout
    tot = 0
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) == 4 and parts[3] in TEST_SYMS:
            tot += int(parts[1], 16)
    return tot


NICE = {
    "tm_mlp": "tinymind int8 (scalar)", "tm_mlp_dsp": "tinymind int8 (+SMLAD)",
    "tm_kws": "tinymind int8 (scalar)", "tm_kws_dsp": "tinymind int8 (+SMLAD)",
    "tflm_cmsis_mlp_int8": "TFLM int8 (CMSIS-NN)", "tflm_ref_mlp_int8": "TFLM int8 (reference)",
    "tflm_cmsis_kws_int8": "TFLM int8 (CMSIS-NN)", "tflm_ref_kws_int8": "TFLM int8 (reference)",
    "tflm_cmsis_mlp_f32": "TFLM float32", "tflm_cmsis_kws_f32": "TFLM float32",
    "eml_mlp": "emlearn float32",
    "tm_rf": "tinymind int8 (QDecisionTree x10 + vote)",
    "tm_rf_inline": "tinymind int8 (QStaticDecisionTree inline x10 + vote)",
    "tm_rf_inline_u8": "tinymind uint8 (QStaticDecisionTree inline x10 + vote)",
    "tm_rf_compact": "tinymind int8 (QStaticDecisionTree compact x10 + vote)",
    "tm_rf_compact_u8": "tinymind uint8 (QStaticDecisionTree compact x10 + vote)",
    "eml_rf_inline": "emlearn int16 (inline)", "eml_rf_loadable": "emlearn int16 (loadable)",
}
for m in ("kws", "ic", "sww"):
    NICE.update({f"tm_mlperf_{m}": "tinymind int8 (scalar)", f"tm_mlperf_{m}_dsp": "tinymind int8 (+SMLAD)",
                 f"tflm_cmsis_mlperf_{m}_int8": "TFLM int8 (CMSIS-NN)", f"tflm_ref_mlperf_{m}_int8": "TFLM int8 (reference)"})
NICE.update({"tm_person": "tinymind int8, default arena plan (scalar)",
             "tm_person_dsp": "tinymind int8, default arena plan (+SMLAD)",
             "tm_person_all": "tinymind int8, overlap=all (scalar)",
             "tm_person_all_dsp": "tinymind int8, overlap=all (+SMLAD)",
             "tm_person_rows": "tinymind int8, row-streamed (scalar)",
             "tm_person_rows_dsp": "tinymind int8, row-streamed (+SMLAD)",
             "tflm_cmsis_person_int8": "TFLM int8 (CMSIS-NN)", "tflm_ref_person_int8": "TFLM int8 (reference)"})
NICE.update({"tm_mlperf_sww_stream": "tinymind int8 step(), one frame (scalar)",
             "tm_mlperf_sww_stream_dsp": "tinymind int8 step(), one frame (+SMLAD)"})
for m in ("eeg", "eeg_swapped", "ecg"):
    NICE.update({f"tm_{m}": "tinymind int8 (scalar)", f"tm_{m}_dsp": "tinymind int8 (+SMLAD)",
                 f"tflm_cmsis_{m}_int8": "TFLM int8 (CMSIS-NN)", f"tflm_ref_{m}_int8": "TFLM int8 (reference)"})
if BOARD["mhz"] == 32:
    # No FPU on the L031: emlearn's MLP, its only MLP path, runs in software float.
    NICE["eml_mlp"] = "emlearn float32 (only MLP path; software float)"
ORDER = {
    "mlp": ["tm_mlp", "tm_mlp_dsp", "tflm_cmsis_mlp_int8", "tflm_ref_mlp_int8", "tflm_cmsis_mlp_f32", "eml_mlp"],
    "kws": ["tm_kws", "tm_kws_dsp", "tflm_cmsis_kws_int8", "tflm_ref_kws_int8", "tflm_cmsis_kws_f32"],
    "rf": ["tm_rf", "tm_rf_compact", "tm_rf_compact_u8", "tm_rf_inline", "tm_rf_inline_u8",
           "eml_rf_inline", "eml_rf_loadable"],
}
for m in ("kws", "ic"):
    ORDER[f"mlperf_{m}"] = [f"tm_mlperf_{m}", f"tm_mlperf_{m}_dsp", f"tflm_cmsis_mlperf_{m}_int8",
                            f"tflm_ref_mlperf_{m}_int8"]
ORDER["mlperf_sww"] = ["tm_mlperf_sww", "tm_mlperf_sww_dsp", "tm_mlperf_sww_stream", "tm_mlperf_sww_stream_dsp",
                       "tflm_cmsis_mlperf_sww_int8", "tflm_ref_mlperf_sww_int8"]

ORDER["person"] = ["tm_person", "tm_person_dsp", "tm_person_all", "tm_person_all_dsp", "tm_person_rows",
                   "tm_person_rows_dsp", "tflm_cmsis_person_int8", "tflm_ref_person_int8"]
for m in ("eeg", "eeg_swapped", "ecg"):
    ORDER[m] = [f"tm_{m}", f"tm_{m}_dsp", f"tflm_cmsis_{m}_int8", f"tflm_ref_{m}_int8"]
data = {lv: parse(lv) for lv in LEVELS}
out = []
mhz = BOARD["mhz"]
if PERSON:
    models = [("person", "TFLite Micro person detection model (MobileNet v1, 96x96x1 -> 2), 4 random int8 inputs")]
elif EEG:
    models = [("eeg", "EEGNet (107 samples x 38 electrodes -> 4), published layer order, 20 test trials"),
              ("eeg_swapped", "The same EEGNet with the electrodes combined first, 20 test trials")]
elif ECG:
    n = data["O2"][0]["tm_ecg"]["n_test"]
    models = [("ecg", f"Heartbeat classifier (80 samples x 2 and 5 spacing values -> 3), {n} test beats")]
elif MLPERF:
    models = [("mlperf_kws", "MLPerf(R) Tiny reference keyword spotting model (DS-CNN, 49x10x1 -> 12), "
               "8 random int8 inputs"),
              ("mlperf_ic", "MLPerf(R) Tiny reference image classification model (ResNet-8, 32x32x3 -> 10), "
               "8 random int8 inputs")]
    if "tm_mlperf_sww" in data["O2"][0]:
        models.append(("mlperf_sww", "MLPerf(R) Tiny reference streaming wake word model (1D DS-CNN, 30 frames x 40 "
                       "-> 3), 8 consecutive windows of random int8 frames; a step() row is one new 32 ms frame, "
                       "the other rows one whole window"))
else:
    n_mlp = data["O2"][0]["tm_mlp"]["n_test"]
    models = [("mlp", f"MLP 64-32-16-10, sklearn digits ({n_mlp} test samples)"),
              ("kws", "KWS CNN 20x20x1 -> conv3x3x8 -> maxpool -> dw3x3 -> pw16 -> avgpool -> fc10")]
if "tm_rf" in data["O2"][0]:
    n_rf = data["O2"][0]["tm_rf"]["n_test"]
    models.append(("rf", f"Random forest, 10 trees, depth 6, sklearn digits, integer features ({n_rf} test samples)"))
for model, title in models:
    labeled = model in ("mlp", "rf")
    out.append(f"## {title}\n")
    out.append(f"| Framework | O2 cycles | O3 cycles | O3 us @{mhz}MHz | flash O2 / O3 (B) | RAM (B) | "
               + ("acc | " if labeled else "") + ("matches own host reference |" if model == "rf" else "int8 bit-exact |"))
    out.append("|---|---:|---:|---:|---:|---:|" + ("---:|" if labeled else "") + "---|")
    for img in ORDER[model]:
        if img not in data["O2"][1]:
            continue
        if not data["O2"][1][img][2]:
            fl, ram = [], 0
            for lv in LEVELS:
                sizes = data[lv][1]
                elf = BOARD["build"].format(lv=lv) + f"/fit/{img}.elf"
                fl.append(sizes[img][0] - sizes["baseline"][0] - test_bytes(elf))
                ram = max(ram, sizes[img][1] - sizes["baseline"][1])
            acc = "- | " if labeled else ""
            out.append(f"| {NICE[img]} | does not fit | does not fit | - | {fl[0]:,} / {fl[1]:,} | {ram:,}+ | {acc}- |")
            continue
        fl, ram = [], None
        cyc = []
        for lv in LEVELS:
            recs, sizes = data[lv]
            r, b = recs[img], recs["baseline"]
            cyc.append(int(r["infer_med"]))
            elf = BOARD["build"].format(lv=lv) + f"/{img}.elf"
            fl.append(sizes[img][0] - sizes["baseline"][0] - test_bytes(elf))
            ram_lv = (int(r["static_ram"]) - int(b["static_ram"])) + (int(r["stack_bytes"]) - int(b["stack_bytes"]))
            ram = ram_lv if ram is None else max(ram, ram_lv)
        r3 = data["O3"][0][img]
        acc = f"{int(r3['correct']) / int(r3['n_test']) * 100:.2f}% | " if labeled else ""
        exact = "yes" if r3.get("hash_match") == "1" else ("n/a (float)" if "hash_match" not in r3 else "NO")
        out.append(f"| {NICE[img]} | {cyc[0]:,} | {cyc[1]:,} | {cyc[1] / mhz:,.0f} | {fl[0]:,} / {fl[1]:,} | {ram:,} | {acc}{exact} |")
    out.append("")
    if model == "rf":
        continue
    # per-layer
    out.append(f"### Per-layer cycles ({model}, each layer timed separately)\n")
    imgs, heads = zip(*[(i, h) for i, h in [(f"tm_{model}_prof", "tinymind scalar"),
                                            (f"tm_{model}_dsp_prof", "tinymind +SMLAD"),
                                            (f"tm_{model}_stream_dsp_prof", "tinymind step() +SMLAD"),
                                            (f"tm_{model}_rows_dsp_prof", "tinymind row-streamed +SMLAD"),
                                            (f"tflm_cmsis_{model}_int8_prof", "TFLM CMSIS-NN")]
                        if i in data["O2"][0]])
    out.append("| Layer | " + " | ".join(f"{h} O2 | {h} O3" for h in heads) + " |")
    out.append("|---|" + "---:|" * (2 * len(heads)))
    def layers(img, lv):
        L = data[lv][0][img]["layers"]
        if not MLPERF:
            return L
        if img.startswith("tflm"):
            # RESHAPE is a few hundred cycles of bookkeeping; tinymind aliases the buffer.
            # SHAPE, STRIDED_SLICE, PACK compute a shape; any other STRIDED_SLICE cuts the data.
            L = [(t, c) for i, (t, c) in enumerate(L) if t not in ("RESHAPE", "SHAPE", "PACK")
                 and not (t == "STRIDED_SLICE" and i > 0 and L[i - 1][0] == "SHAPE")]
            # An ELU is three TFLM operators and one tinymind table.
            joined = []
            for t, c in L:
                if joined and joined[-1][0].startswith("DEQUANTIZE") and t in ("ELU", "QUANTIZE"):
                    joined[-1] = (joined[-1][0] + "+" + t, joined[-1][1] + c)
                else:
                    joined.append((t, c))
            return joined
        # tinymind pads SAME convolutions in a separate pass: count it with its layer.
        merged, pad = [], 0
        for t, c in L:
            if t.endswith("_pad"):
                pad += c
            else:
                merged.append((t + (" (+pad)" if pad else ""), c + pad))
                pad = 0
        return merged

    n = len(layers(imgs[0], "O2"))
    for i in range(n):
        cells = []
        for img in imgs:
            for lv in LEVELS:
                L = layers(img, lv)
                cells.append(f"{L[i][1]:,}" if i < len(L) else "-")
        tag = layers(imgs[0], "O2")[i][0]
        if MLPERF and imgs[-1].startswith("tflm"):
            tag += " / " + layers(imgs[-1], "O2")[i][0]
        out.append(f"| {tag} | " + " | ".join(cells) + " |")
    out.append("")

open(BOARD["out"], "w").write("\n".join(out) + "\n")
print("\n".join(out))
