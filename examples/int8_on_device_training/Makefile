# On-device training of an int8 CNN after an input domain shift: the
# examples/onnx_digits_int8 model generated trainable once per method
# (generate.py), adapted on a few shifted digits per class. The generated
# headers are committed; `make regenerate` rebuilds them (needs a Python with
# numpy and onnx in a venv, never the system Python).
#
# Training runs in float: TINYMIND_ENABLE_FLOAT=1 (the deltas) and STD=1 (this
# driver's softmax uses std::exp).
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/int8_on_device_training
SOURCES=int8_on_device_training.cpp
INCLUDES=-I. -I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
PY ?= python3

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./int8_on_device_training && cd ../

regenerate :
	$(PY) -I generate.py

plot :
	python3 plot.py

clean :
	rm -rf ./output
