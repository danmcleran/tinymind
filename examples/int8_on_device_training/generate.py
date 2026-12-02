#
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
#

"""Generate the trainable models of the int8 on-device training example from
the committed int8 digits model (examples/onnx_digits_int8/models/
digits_int8.onnx), one per adaptation method, all sharing one weights header.

    make regenerate PY=<python with numpy and onnx, in a venv>

Writes, next to this script:
  weights.hpp         the int8 model's weights, biases and requantizers
  model_<method>.hpp  the model with trainable= set for that method, in
                      namespace adapt::<method>, with float deltas
  model_<method>_q.hpp
                      the same with q12.20 fixed-point deltas
                      (QValue<12, 20>), in namespace adapt::<method>_q:
                      no floating point at all on the target

The first five methods leave the trunk (two convolutions, the residual Add and
the max pool) frozen and train only the layers after it; the last trains
through it:

  head       the dense layer's weights and biases (head-only fine-tuning)
  bias       the biases of the depthwise, pointwise and dense layers
             (bias-only, the update that needs no stored input activation)
  bias_head  those biases and the dense layer's weights
  sparse     the depthwise and pointwise biases, 4 of the pointwise layer's
             16 output channels, and the dense layer (a sparse update)
  last_two   every pointwise and dense weight and bias
  all_bias_head
             every layer's biases, the two convolutions and their residual
             Add included, and the dense weights
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "apps", "import_onnx"))
import tinymind_import_onnx as ti  # noqa: E402
import tinymind_model_codegen as cg  # noqa: E402

MODEL = os.path.join(HERE, "..", "onnx_digits_int8", "models", "digits_int8.onnx")
NAMESPACE = "adapt"
# The pointwise channels the sparse update trains: four of sixteen, fixed in
# advance (the paper this follows found the choice of channels matters little).
SPARSE_CHANNELS = [0, 4, 8, 12]
METHODS = {
    "head": {"fc_Gemm": "weights"},
    "bias": {"dw_Conv": "bias", "pw_Conv": "bias", "fc_Gemm": "bias"},
    "bias_head": {"dw_Conv": "bias", "pw_Conv": "bias", "fc_Gemm": "weights"},
    "sparse": {"dw_Conv": "bias", "pw_Conv": SPARSE_CHANNELS, "fc_Gemm": "weights"},
    "last_two": {"pw_Conv": "weights", "fc_Gemm": "weights"},
    "all_bias_head": {"c1_Conv": "bias", "c2_Conv": "bias", "dw_Conv": "bias", "pw_Conv": "bias",
                      "fc_Gemm": "weights"},
}


def main():
    layers = ti.parse_onnx_model(MODEL)
    ti.emit_weights_header(os.path.join(HERE, "weights.hpp"), NAMESPACE, layers)
    for method, spec in METHODS.items():
        gen = cg.emit_model_header(os.path.join(HERE, f"model_{method}.hpp"), NAMESPACE, layers, "weights.hpp",
                                   nested_namespace=method, trainable=spec, train_value_type="float")
        print(f"{method:10s} arena {gen.plan.arena_size} B, deltas {gen.train.delta_size} floats, "
              f"backward() from layer {gen.train.logits} to layer {gen.train.first}")
        cg.emit_model_header(os.path.join(HERE, f"model_{method}_q.hpp"), NAMESPACE, layers, "weights.hpp",
                             nested_namespace=f"{method}_q", trainable=spec, train_value_type="q12.20")


if __name__ == "__main__":
    main()
