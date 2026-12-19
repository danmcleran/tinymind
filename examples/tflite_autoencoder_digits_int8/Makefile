# Anomaly detection with an int8 autoencoder on tinymind: digits 0 to 4 are
# normal, and unseen digits and damaged ones are found by the generated
# model's reconstruction error, every output checked against TFLite Micro's
# (reference.hpp).

MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/tflite_autoencoder_digits_int8
SOURCES=tflite_autoencoder_digits_int8.cpp
INCLUDES=-I. -I../../cpp -I../../cpp/include -I../../include/
# The model and its scorer need neither FLOAT nor STD; the driver's Gaussian
# baselines are fitted on the host (buildQGaussianAnomaly), which needs both.
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
PY ?= ../../apps/import_tflite/.venv/bin/python

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./tflite_autoencoder_digits_int8 && cd ../

bench :
	cd ./output && ./tflite_autoencoder_digits_int8 --bench > tflite_autoencoder_digits_int8_bench.csv && cd ../

golden :
	cd ./output && ./tflite_autoencoder_digits_int8 --golden > tflite_autoencoder_digits_int8.golden && cd ../

# Retrains the model and rewrites models/autoencoder_digits_int8.tflite,
# weights.hpp, model.hpp and reference.hpp (needs apps/import_tflite's
# tensorflow + tflite-micro venv).
regenerate :
	$(PY) -I train.py

# Float AUROCs over five seeds and both class splits (writes nothing).
study :
	$(PY) -I train.py --study

plot :
	python3 plot.py

clean :
	rm -f ./output/*

.PHONY: default release run bench golden regenerate study plot clean
