# Simple Makefile for the DQN cart-pole example
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
OUT=./output/dqn_cartpole
SOURCES=dqn_cartpole.cpp
INCLUDES=-I../../cpp -I../../cpp/include -I../../include/
# float and std for the simulated cart and pole; the learner is fixed point
DEFINES=-DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1

default:
	$(MKDIR)
	$(CC) -g $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

release :
	$(MKDIR)
	$(CC) -g -O3 $(WARN) -o $(OUT) $(SOURCES) $(INCLUDES) $(DEFINES)

run :
	cd ./output && ./dqn_cartpole && cd ../

plot :
	python3 ./plot.py

clean:
	rm -f ./output/*
