# Tests for the TFLite importer. Needs a Python with numpy, tensorflow and
# tflite-micro (TFLM's Python interpreter), and a host g++; use a venv, never
# the system Python:
#
#   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
#
# requirements.txt pins the last tflite-micro that rounds int8 rescaling twice.
# requirements-single-rounding.txt pins the first that rounds once; use a second
# venv for it. The tests build the models to match (see "Rounding" in README.md).
#
# tf_keras (Keras 2, matching the tensorflow version) builds the LSTM models:
# TFLiteConverter fuses only a Keras 2 LSTM; the LSTM tests are skipped
# without it.
#   make test PY=.venv/bin/python
#
# Pull requests do not run these, because tensorflow and tflite-micro are
# large; .github/workflows/importers-nightly.yml does. The importer itself
# needs only numpy; examples/tflite_digits_int8 runs a model it
# generated in CI, and examples/tflite_streaming_int8 a streaming one.
PY ?= python3

test:
	$(PY) -I test_import_tflite.py -v

# The audio front end importer (tinymind_import_frontend.py) against TFLite
# Micro's signal library. TINYMIND_TFLM_DIR, a TFLite Micro checkout, adds
# micro_speech's own preprocessor model.
test-frontend:
	$(PY) -I test_import_frontend.py -v

# Random models against TensorFlow Lite and TFLite Micro (random_models.py).
SEED ?= 1
COUNT ?= 100
JOBS ?= 4
test-random:
	$(PY) -I random_models.py --seed $(SEED) --count $(COUNT) --jobs $(JOBS)

.PHONY: test test-frontend test-random
