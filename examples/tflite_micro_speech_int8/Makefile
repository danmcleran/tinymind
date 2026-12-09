# TensorFlow Lite Micro's micro_speech on tinymind: the audio front end imported from
# TFLM's preprocessor model and the keyword model imported from its .tflite,
# every feature and score checked against TFLM's interpreter (reference.hpp).

MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/tflite_micro_speech_int8
SOURCES=tflite_micro_speech_int8.cpp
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
	cd ./output && ./tflite_micro_speech_int8 && cd ../

bench :
	cd ./output && ./tflite_micro_speech_int8 --bench > tflite_micro_speech_int8_bench.csv && cd ../

golden :
	cd ./output && ./tflite_micro_speech_int8 --golden > tflite_micro_speech_int8.golden && cd ../

# Rewrites frontend.hpp, model.hpp, weights.hpp and reference.hpp from the
# two models in models/ and TFLite Micro's interpreter (needs
# apps/import_tflite's tensorflow + tflite-micro venv).
regenerate :
	$(PY) -I regenerate.py

plot :
	python3 plot.py

clean :
	rm -f ./output/*

.PHONY: default release run bench golden regenerate plot clean
