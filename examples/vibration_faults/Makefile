# Vibration fault classification: integer sensor features (cpp/qfeatures.hpp)
# against the log-mel front end (cpp/qmel.hpp), each feeding one
# host-fitted full-covariance Gaussian per condition (cpp/qanomaly.hpp).
# FLOAT + STD are on for the table builders, the fits and the metrics; the
# feature and scoring path is pure integer. -ffp-contract=off keeps the
# synthetic machine's double arithmetic unfused, so a compiler that fuses
# multiply-adds (GCC at -march=x86-64-v3) reproduces the README's numbers.
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic -ffp-contract=off
OUT=./output/vibration_faults
SOURCES=vibration_faults.cpp
INCLUDES=-I../../cpp -I../../cpp/include -I../../include/
DEFINES=-DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1

default :
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./vibration_faults && cd ../

plot :
	python3 plot.py

clean :
	rm -f ./output/*
