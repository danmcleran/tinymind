# Makefile for the overflow unit tests: the fixed-point half of the library
# built with TINYMIND_CHECK_QVALUE_OVERFLOW, where no QValue operator may wrap.
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
SOURCES=overflow_unit_test.cpp ../../cpp/lookupTables.cpp
DEFINES=-DTINYMIND_CHECK_QVALUE_OVERFLOW=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
	-DTINYMIND_USE_SIGMOID_4_12=1 -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_SIGMOID_16_16=1 \
	-DTINYMIND_USE_TANH_4_12=1 -DTINYMIND_USE_TANH_8_8=1 -DTINYMIND_USE_TANH_16_16=1 \
	-DTINYMIND_USE_EXP_4_12=1 -DTINYMIND_USE_EXP_8_8=1 -DTINYMIND_USE_EXP_16_16=1 \
	-DTINYMIND_USE_LOG_8_8=1 -DTINYMIND_USE_LOG_16_16=1
INCLUDES=-I../include -I../../include -I../../cpp -I../../cpp/include -I${BOOST_HOME}
OUT=./output/overflow_unit_test

overflow_unit_test:
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(DEFINES) $(INCLUDES)

run:
	./output/overflow_unit_test

coverage:
	$(MKDIR)
	$(CC) --coverage -O0 -g $(WARN) -o $(OUT) $(SOURCES) $(DEFINES) $(INCLUDES)

clean:
	rm -f ./output/*
