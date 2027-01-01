# TFLite -> tinymind: a small network that sorts heartbeats into three classes,
# trained in Keras, converted by TFLiteConverter and run as int8 code
# apps/import_tflite generated. Every output must equal TFLM's. The model, the
# generated headers and 60 test beats are committed; `make regenerate` rebuilds
# them and needs the recordings (`make data`, 77 MB from PhysioNet, kept outside
# the repository in $(DATA)) and a Python with numpy, tensorflow and tflite-micro
# in a venv, never the system Python.
#
# Freestanding library configuration: FLOAT=0 and STD=0. The generated model
# needs neither; only this driver's file I/O and timer are hosted.
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/tflite_ecg_int8
SOURCES=tflite_ecg_int8.cpp
INCLUDES=-I. -I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
PY ?= python3
DATA ?= $(HOME)/datasets/mitdb/1.0.0
# Trainings to run at the same time, one thread each.
JOBS ?= 4

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./tflite_ecg_int8 && cd ../

bench :
	cd ./output && ./tflite_ecg_int8 --bench > tflite_ecg_int8_bench.csv && cd ../

golden :
	cd ./output && ./tflite_ecg_int8 --golden > tflite_ecg_int8.golden && cd ../

test-set :
	cd ./output && ./tflite_ecg_int8 --test-set ../test_set.bin && cd ../

data :
	$(PY) -I fetch_data.py $(DATA)

# Trains on the 21 training people and runs the 22 test recordings.
regenerate :
	$(PY) train.py $(DATA)

# Four networks, five seeds, seven folds of the training people.
cross-validate :
	for n in chosen no_usual_beat spacing_only long_window_only; do for s in 1 2 3 4 5; do echo $$n $$s; done; done | \
	  xargs -P $(JOBS) -L 1 sh -c '$(PY) train.py $(DATA) --threads 1 --cross-validate $$0 --seed $$1'

plot :
	python3 plot.py

clean :
	rm -f ./output/*
