#!/usr/bin/env python3
"""Write reference_single_rounding.hpp: the outputs in which a TensorFlow Lite
for Microcontrollers that rounds its int8 rescaling once (its default since
2026-12-16) differs from reference.hpp, whose outputs come from one that rounds
twice. The model, models/digits_int8.tflite, is the same.

Needs numpy and the packages of
apps/import_tflite/requirements-single-rounding.txt in a venv:

    make reference-single-rounding PY=<venv>/bin/python
"""
import importlib.metadata
import os
import re
import sys

import numpy as np
from tflite_micro.python.tflite_micro import runtime as tflm_runtime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "apps", "import_tflite"))
import tinymind_import_tflite as tt  # noqa: E402


def array(header: str, name: str) -> np.ndarray:
    body = re.search(rf"\b{name}\[\d+\] = \{{([^}}]*)\}}", header)
    return np.array([int(v) for v in body[1].split(",")])


def main():
    version = importlib.metadata.version("tflite-micro")
    if not re.fullmatch(r"0\.dev\d{8,}", version) or version < "0.dev20261216":
        sys.exit(f"tflite-micro {version} rounds twice; use requirements-single-rounding.txt")
    with open(os.path.join(HERE, "reference.hpp")) as f:
        header = f.read()
    table, twice = array(header, "kPixelToInput"), array(header, "kTflmOutput")
    rows = np.loadtxt(os.path.join(HERE, "..", "optical_digits", "optdigits.tes"), delimiter=",", dtype=int)
    with open(os.path.join(HERE, "models", "digits_int8.tflite"), "rb") as f:
        interp = tflm_runtime.Interpreter.from_bytes(f.read())
    once = []
    for row in rows:
        interp.set_input(table[row[:64]].astype(np.int8).reshape(1, 8, 8, 1), 0)
        interp.invoke()
        once.append(np.array(interp.get_output(0)).reshape(-1).astype(int))
    once = np.concatenate(once)
    changed = np.flatnonzero(once != twice)
    print(f"{len(changed)} of {len(once)} outputs differ, by at most {np.abs(once - twice).max()}")
    entries = [f"{{{i}, {once[i]}}}" for i in changed]
    lines = [", ".join(entries[i:i + 8]) for i in range(0, len(entries), 8)]
    with open(os.path.join(HERE, "reference_single_rounding.hpp"), "w") as f:
        f.write(tt.ti.copyright_block("examples/tflite_digits_int8/reference_single_rounding.py")
                + "\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\nnamespace digits {\n"
                "    // Where TFLM's outputs differ from kTflmOutput (reference.hpp) when it\n"
                "    // rounds its rescaling once: the index in kTflmOutput and the value.\n"
                "    struct SingleRoundingOutput\n    {\n        uint16_t index;\n        int8_t value;\n    };\n\n"
                f"    constexpr std::size_t kSingleRoundingCount = {len(entries)};\n"
                "    constexpr SingleRoundingOutput kSingleRoundingOutput[kSingleRoundingCount] = {\n        "
                + ",\n        ".join(lines) + "\n    };\n} // namespace digits\n")


if __name__ == "__main__":
    main()
