# TFLite -> tinymind: EEGNet with ELU for motor imagery EEG, trained in Keras,
# converted by TFLiteConverter and run as int8 code apps/import_tflite
# generated, in the published layer order and with the electrodes combined
# first. Every output must equal TFLM's. The models, the generated headers and
# 20 test trials are committed; `make regenerate` rebuilds them and needs the
# recordings (`make data`, about 1.7 GB from PhysioNet, kept outside the
# repository in $(DATA)) and a Python with numpy, tensorflow and tflite-micro in
# a venv, never the system Python.
#
# Freestanding library configuration: FLOAT=0 and STD=0. The generated models
# need neither; only this driver's file I/O and timer are hosted.
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/tflite_eegnet_int8
SOURCES=tflite_eegnet_int8.cpp
INCLUDES=-I. -I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
PY ?= python3
DATA ?= $(HOME)/datasets/eegmmidb/1.0.0

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./tflite_eegnet_int8 && cd ../

bench :
	cd ./output && ./tflite_eegnet_int8 --bench > tflite_eegnet_int8_bench.csv && cd ../

golden :
	cd ./output && ./tflite_eegnet_int8 --golden > tflite_eegnet_int8.golden && cd ../

test-set :
	cd ./output && ./tflite_eegnet_int8 --test-set ../test_set.bin && cd ../

data :
	$(PY) -I fetch_data.py $(DATA)

regenerate :
	$(PY) train.py $(DATA)

# One fold: make cross-validate FOLD=0 (0 to 3; `make regenerate` runs fold 4).
cross-validate :
	$(PY) train.py $(DATA) --fold $(FOLD)

plot :
	python3 plot.py

clean :
	rm -f ./output/*
