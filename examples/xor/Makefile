# Simple Makefile for the XOR neural network example
# Enable C++ iostreams and compile the Q16.16 tanh + sigmoid activation LUTs
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/xor
SOURCES=xor.cpp xornet.cpp ../../cpp/lookupTables.cpp
INCLUDES=-I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)
	$(CC) -c xornet.cpp $(WARN) -o ./output/xornet.o $(INCLUDES) $(DEFINES)
	$(CC) -c ../../cpp/lookupTables.cpp $(WARN) -o ./output/lookupTables.o $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)
	$(CC) -c xornet.cpp -O3 $(WARN) -o ./output/xornet.o $(INCLUDES) $(DEFINES)
	$(CC) -c ../../cpp/lookupTables.cpp -O3 $(WARN) -o ./output/lookupTables.o $(INCLUDES) $(DEFINES)

# The memory a complete network takes. For a microcontroller:
#   make size SIZE_CC=arm-none-eabi-g++ SIZE=arm-none-eabi-size SIZE_FLAGS="-mcpu=cortex-m4 -mthumb -ffreestanding -fno-exceptions -fno-rtti -fno-threadsafe-statics"
SIZE_CC=$(CC)
SIZE=size
SIZE_OPT=-Os
SIZE_FLAGS=
SIZE_DEFINES=-DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1

size :
	$(MKDIR)
	$(SIZE_CC) -c xornet_size.cpp $(SIZE_OPT) $(SIZE_FLAGS) $(WARN) -o ./output/trainable.o $(INCLUDES) $(SIZE_DEFINES)
	$(SIZE_CC) -c xornet_size.cpp $(SIZE_OPT) $(SIZE_FLAGS) $(WARN) -DXOR_IS_TRAINABLE=false -o ./output/inference.o $(INCLUDES) $(SIZE_DEFINES)
	$(SIZE_CC) -c ../../cpp/lookupTables.cpp $(SIZE_OPT) $(SIZE_FLAGS) $(WARN) -o ./output/tables.o $(INCLUDES) $(SIZE_DEFINES)
	$(SIZE) ./output/trainable.o ./output/inference.o ./output/tables.o

run :
	cd ./output && ./xor && cd ../

plot :
	python3 plot.py

plot-trajectory :
	python3 ../../unit_test/nn/nn_plot.py output/nn_fixed_xor.txt

clean :
	rm -f ./output/*
