# Tests for the ONNX importer. Needs a Python with numpy, torch, onnx and
# onnxruntime, and a host g++; use a venv, never the system Python:
#
#   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
#   make test PY=.venv/bin/python
#
# Pull requests do not run these, because torch and onnxruntime are large;
# .github/workflows/importers-nightly.yml does.
PY ?= python3

test:
	$(PY) -I test_import_onnx.py -v

# Random models against ONNX Runtime (random_models.py).
SEED ?= 1
COUNT ?= 100
JOBS ?= 4
test-random:
	$(PY) -I random_models.py --seed $(SEED) --count $(COUNT) --jobs $(JOBS)

.PHONY: test test-random
