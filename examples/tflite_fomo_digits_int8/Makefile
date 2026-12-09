# FOMO-style object detection on tinymind: digits found as centroids in
# 32 x 32 scenes by a generated int8 model and QFomoDecoder, every output
# checked against TFLite Micro's (reference.hpp).

MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/tflite_fomo_digits_int8
SOURCES=tflite_fomo_digits_int8.cpp
INCLUDES=-I. -I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
PY ?= ../../apps/import_tflite/.venv/bin/python

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./tflite_fomo_digits_int8 && cd ../

bench :
	cd ./output && ./tflite_fomo_digits_int8 --bench > tflite_fomo_digits_int8_bench.csv && cd ../

golden :
	cd ./output && ./tflite_fomo_digits_int8 --golden > tflite_fomo_digits_int8.golden && cd ../

# Retrains the model and rewrites models/fomo_digits_int8.tflite,
# weights.hpp, model.hpp and reference.hpp (needs apps/import_tflite's
# tensorflow + tflite-micro venv).
regenerate :
	$(PY) -I train.py

plot :
	python3 plot.py

clean :
	rm -f ./output/*

.PHONY: default release run bench golden regenerate plot clean
