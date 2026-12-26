# The Tier 1 work (#295 to #300) on the board: cycles per call for the
# generated digits model (int8, int4 dense layer, 16x8, test-time
# adaptation), a 256-sample log-mel
# frame and its MFCCs, k-means and Gaussian anomaly scores, and one k-means
# learning step. Shares the board support and the ST-LINK selection of
# ../framework_comparison_f411. See README.md.
#
# One workload group per image (IMG=int8 | int4 | palette | blob | mnv3 | 16x8 | tta | features | faults | autoencoder | detect | speech | train), so each
# fits the L031K6's 32 KB of flash:
#
#   make IMG=int8                build build/<BOARD>/<LEVEL>/<IMG>.elf
#   make IMG=int8 run            flash + capture -> results/raw_<IMG>_<BOARD>_<LEVEL>.txt
#   make BOARD=l031 LEVEL=O2 IMG=features run
#   make BOARD=h753 DSP=1 all-run   Cortex-M7 NUCLEO-H753ZI, every image
#   make all-run                 every image on the selected board and level
#   make TOOLCHAIN=clang IMG=int8 run   the same image built by clang++ (see below)
#
# `run` fails unless every workload reproduces the host's output hashes.

BOARD ?= f411
LEVEL ?= O3
IMG   ?= int8
TM    ?= ../..
FC    := ../framework_comparison_f411
DIGITS := $(TM)/examples/onnx_digits_int8

ifeq ($(BOARD),f411)
  CPU        = -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16
  BOARD_SRC  = $(FC)/board/board.cpp
  LDSCRIPT   = $(FC)/board/stm32f411re.ld
  OCD_TARGET = target/stm32f4x.cfg
else ifeq ($(BOARD),l031)
  CPU        = -mcpu=cortex-m0plus -mthumb -mfloat-abi=soft
  BOARD_SRC  = $(FC)/board/board_l031k6.cpp
  LDSCRIPT   = $(FC)/board/stm32l031k6.ld
  OCD_TARGET = target/stm32l0.cfg
else ifeq ($(BOARD),h753)
  CPU        = -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16
  BOARD_SRC  = $(FC)/board/board_h753zi.cpp
  LDSCRIPT   = $(FC)/board/stm32h753zi.ld
  OCD_TARGET = target/stm32h7x_dual_bank.cfg
else
  $(error BOARD must be f411, l031 or h753)
endif

ifeq ($(IMG),int8)
  WORK = WORK_INT8
else ifeq ($(IMG),int4)
  WORK = WORK_INT4
else ifeq ($(IMG),palette)
  WORK = WORK_PALETTE
else ifeq ($(IMG),blob)
  WORK = WORK_BLOB
else ifeq ($(IMG),mnv3)
  WORK = WORK_MNV3
else ifeq ($(IMG),16x8)
  WORK = WORK_16X8
else ifeq ($(IMG),tta)
  WORK = WORK_TTA
  # The L031K6's flash holds forwardAdapted() alone: no forward() (timed by
  # IMG=int8) and no calibrate() (the targets come from the host).
  ifeq ($(BOARD),l031)
    WORK += -DTTA_BOARD_SMALL
  endif
else ifeq ($(IMG),features)
  WORK = WORK_FEATURES
else ifeq ($(IMG),faults)
  WORK = WORK_FAULTS
else ifeq ($(IMG),autoencoder)
  # examples/tflite_autoencoder_digits_int8 and its reconstruction error.
  WORK = WORK_AUTOENCODER
else ifeq ($(IMG),detect)
  WORK = WORK_DETECT
  # SSD MobileNet's 1,917 anchors x 91 scores (174 KB per input, 49 KB of
  # scratch) fit only the F411 and the H753.
  ifneq ($(filter $(BOARD),f411 h753),)
    WORK += -DDETECT_SSD
  endif
else ifeq ($(IMG),speech)
  # examples/tflite_micro_speech_int8: 16.6 KB of weights and a second of
  # audio do not fit the L031K6.
  ifeq ($(BOARD),l031)
    $(error IMG=speech needs the F411 or the H753)
  endif
  WORK = WORK_SPEECH
  SPEECH_AUDIO = build/speech_audio.h
else ifeq ($(IMG),train)
  # Float training steps must round as on the host, which has no FMA.
  WORK = WORK_TRAIN -ffp-contract=off
  LAYERS ?= 0
  # TRAIN=<method> builds one method only (the L031K6's 8 KB of RAM holds one
  # method's trained parameters at a time); the default is every method.
  TRAIN ?= all
  ifneq ($(TRAIN),all)
    WORK += -DTRAIN_ONLY_$(TRAIN)
    TRAIN_SUFFIX = _$(TRAIN)
  endif
  # VALUE=q times the models generated with q12.20 deltas (no floating point).
  VALUE ?= float
  ifeq ($(VALUE),q)
    WORK += -DTRAIN_FIXED
    TRAIN_SUFFIX := _q$(TRAIN_SUFFIX)
  endif
else
  $(error IMG must be int8, int4, palette, blob, mnv3, 16x8, tta, features, faults, autoencoder, detect, speech or train)
endif

# DSP=1 (F411 and H753) turns on the Arm DSP backend (SMLAD dot products),
# which the library leaves off by default; its own build directory and
# results file keep the two builds apart.
DSP ?= 0
ifeq ($(DSP),1)
  ifeq ($(BOARD),l031)
    $(error DSP=1 needs the Cortex-M4 or M7 (BOARD=f411 or h753); the Cortex-M0+ has no DSP extension)
  endif
  DSP_DEFS = -DTINYMIND_ENABLE_SIMD_ARM_DSP=1
  SUFFIX   = _dsp
else
  DSP_DEFS =
  SUFFIX   =
endif

# LAYERS=1 also times each layer of the digits models on its own. The extra
# copies of the layers do not fit the L031K6's flash, so it defaults on for
# the F411 and the H753 only.
# The blob image's layers are built from ModelParams inside forward(), so it
# has no layer objects to time one by one.
BIG_BOARD = $(filter $(BOARD),f411 h753)
ifeq ($(BIG_BOARD),)
  LAYERS ?= 0
else ifneq ($(filter $(IMG),blob mnv3 faults autoencoder detect tta speech),)
  LAYERS ?= 0
else
  LAYERS ?= 1
endif
ifeq ($(LAYERS),1)
  DSP_DEFS += -DTIME_LAYERS
  SUFFIX   := $(SUFFIX)_layers
endif

RAW := results/raw_$(IMG)_$(BOARD)_$(LEVEL)$(SUFFIX)$(TRAIN_SUFFIX).txt
B   := build/$(BOARD)/$(LEVEL)$(SUFFIX)$(TRAIN_SUFFIX)

# TOOLCHAIN=clang builds the image with clang++ through
# ../framework_comparison_f411/clang-arm-cxx (-munaligned-access where the core
# has it, -fshort-enums, GCC's libstdc++ headers, linked by the GCC driver), so
# only the compiler differs from the GCC image. Its own build directory and
# results file (<B>-clang, raw_*_clang.txt) keep the two apart.
TOOLCHAIN ?= gcc
ifeq ($(TOOLCHAIN),clang)
  B   := $(B)-clang
  RAW := $(basename $(RAW))_clang.txt
  TM_CXX       = $(FC)/clang-arm-cxx
  COMPILER_ID  = $(or $(CLANGXX),clang++)
else ifeq ($(TOOLCHAIN),gcc)
  TM_CXX       = $(CXX)
  COMPILER_ID  = $(CXX)
else
  $(error TOOLCHAIN must be gcc or clang)
endif

# Probe serials (STLINK_f411 / STLINK_l031 / STLINK_h753) live in the untracked local.mk
# next door; STLINK=<serial> on the command line overrides it.
-include $(FC)/local.mk
STLINK ?= $(STLINK_$(BOARD))
# ST-LINK/V2-1 ports are named ..._STLink_<serial>, the H753's STLINK-V3 ..._STLINK-V3_<serial>.
PORT   ?= $(firstword $(wildcard /dev/serial/by-id/usb-STMicroelectronics_*_STLink_$(STLINK)-if02 \
                                 /dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_$(STLINK)-if02))

CXX      = arm-none-eabi-g++
HOST_CXX ?= g++
SIZE     = arm-none-eabi-size
TM_INC   = -I$(TM)/cpp -I$(TM)/cpp/include -I$(TM)/include -I$(DIGITS) -DTINYMIND_ENABLE_QUANTIZATION=1
CXXFLAGS = $(CPU) -$(LEVEL) -g -ffunction-sections -fdata-sections -Wall -Wextra -Werror -std=c++14 \
           -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit $(EXTRA)
LD       = -L$(FC)/board -T $(LDSCRIPT) -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections
TM_HDRS  = $(shell find $(TM)/cpp $(TM)/include -name '*.hpp' -o -name '*.h') $(wildcard $(DIGITS)/*.hpp) \
           $(wildcard $(TM)/examples/int8_on_device_training/*.hpp) \
           $(wildcard $(TM)/examples/tflite_mobilenet_v3_int8/*.hpp) \
           $(wildcard $(TM)/examples/tflite_micro_speech_int8/*.hpp) \
           $(wildcard $(TM)/examples/tflite_autoencoder_digits_int8/*.hpp)

all: $(B)/$(IMG).elf

build/gen_tables: gen_tables.cpp tier1_common.hpp $(TM_HDRS)
	@mkdir -p $(@D)
	$(HOST_CXX) -std=c++14 -O2 -ffp-contract=off -Wall -Wextra -Werror $(TM_INC) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 \
	    -I. gen_tables.cpp -o $@

build/tables.h: build/gen_tables $(TM)/examples/optical_digits/optdigits.tes $(DIGITS)/models/digits_int8.bin \
                $(TM)/examples/tflite_mobilenet_v3_int8/reference.hpp
	./build/gen_tables $(TM)/examples/optical_digits/optdigits.tes $@ $(DIGITS)/models/digits_int8.bin

# The "yes" recording of examples/tflite_micro_speech_int8 as a C array.
build/speech_audio.h: $(TM)/examples/tflite_micro_speech_int8/testdata/yes_1000ms.wav
	@mkdir -p $(@D)
	python3 -I -c "import sys, wave, array; w = wave.open(sys.argv[1]); a = array.array('h', w.readframes(w.getnframes())); \
	    print('static const int16_t kSpeechAudio[%d] = {%s};' % (len(a), ', '.join(map(str, a))))" $< > $@

$(B)/$(IMG).elf: tier1_bench.cpp tier1_common.hpp build/tables.h $(SPEECH_AUDIO) $(BOARD_SRC) $(TM_HDRS) Makefile
	@mkdir -p $(@D)
	$(TM_CXX) $(CXXFLAGS) $(DSP_DEFS) -D$(WORK) -I. -Ibuild -I$(FC)/board $(TM_INC) -o $@ $< $(BOARD_SRC) $(LD)
	@$(SIZE) $@ | tail -1

OPENOCD = openocd -f interface/stlink.cfg -c "adapter serial $(STLINK)" -f $(OCD_TARGET)
CAPTURE_MAX ?= 60

run: $(B)/$(IMG).elf
	@test -n "$(STLINK)" || { echo "no ST-LINK selected: set STLINK_$(BOARD) in $(FC)/local.mk or pass STLINK=<serial>"; exit 1; }
	@test -n "$(PORT)" || { echo "no VCP found for ST-LINK $(STLINK)"; exit 1; }
	@mkdir -p results
	@$(OPENOCD) -c "program $< verify exit" >/dev/null 2>&1 || { echo "flashing via ST-LINK $(STLINK) failed"; exit 1; }
	-@fuser -k $(PORT) >/dev/null 2>&1; stty -F $(PORT) 115200 raw -echo
	@( timeout $(CAPTURE_MAX) cat $(PORT) > $(B)/$(IMG).raw & ) ; sleep 0.5 ; \
	  $(OPENOCD) -c "init; reset run; shutdown" >/dev/null 2>&1 ; \
	  n=0; until tr -d '\r' < $(B)/$(IMG).raw | grep -q '^# end bench' || [ $$n -ge $$((2 * $(CAPTURE_MAX))) ]; do sleep 0.5; n=$$((n + 1)); done; \
	  fuser -k $(PORT) >/dev/null 2>&1; true
	@{ echo "img=$(IMG) board=$(BOARD) level=$(LEVEL) dsp=$(DSP) toolchain=$(TOOLCHAIN) compiler=$$($(COMPILER_ID) --version | head -1)"; \
	   echo "size $$($(SIZE) $< | tail -1)"; \
	   tr -d '\r' < $(B)/$(IMG).raw | sed -n '/^# begin bench/,/^# end bench/p'; } > $(B)/$(IMG).txt
	@grep -q '^# end bench' $(B)/$(IMG).txt || { echo "capture failed"; exit 1; }
	@cat $(B)/$(IMG).txt
	@! grep -Eq 'match=0' $(B)/$(IMG).txt || { echo "output hash mismatch: board differs from host"; exit 1; }
	@cp $(B)/$(IMG).txt $(RAW)

# The training images, float and q12.20 deltas: every method in one image on
# the F411; on the L031 one image per method, and the float ones at -O2 only
# (at -O3 none fits its 32 KB of flash; the q12.20 ones do, except sparse's).
TRAIN_METHODS = head bias bias_head sparse last_two
TRAIN_METHODS_Q = $(if $(filter l031O3,$(BOARD)$(LEVEL)),$(filter-out sparse,$(TRAIN_METHODS)),$(TRAIN_METHODS))

all-run:
	@for img in int8 int4 palette blob mnv3 16x8 tta features faults autoencoder detect speech; do \
	  if [ "$(BOARD)$(LEVEL)$$img" = l031O3tta ]; then echo "IMG=tta: skipped on the L031 at -O3 (does not fit its flash); run LEVEL=O2"; continue; fi; \
	  if [ "$(BOARD)$$img" = l031speech ]; then echo "IMG=speech: skipped on the L031 (does not fit its flash)"; continue; fi; \
	  if [ "$(BOARD)$$img" = l031mnv3 ]; then echo "IMG=mnv3: skipped on the L031 (does not fit its flash)"; continue; fi; \
	  $(MAKE) --no-print-directory IMG=$$img DSP=$(DSP) run || exit 1; done
ifeq ($(BOARD),l031)
ifeq ($(LEVEL),O3)
	@echo "IMG=train VALUE=float: skipped on the L031 at -O3 (no method fits its flash); run LEVEL=O2"
else
	@for t in $(TRAIN_METHODS); do $(MAKE) --no-print-directory IMG=train TRAIN=$$t run || exit 1; done
endif
	@for t in $(TRAIN_METHODS_Q); do $(MAKE) --no-print-directory IMG=train VALUE=q TRAIN=$$t run || exit 1; done
else
	@$(MAKE) --no-print-directory IMG=train DSP=$(DSP) run
	@$(MAKE) --no-print-directory IMG=train VALUE=q DSP=$(DSP) run
endif

clean:
	rm -rf build

.PHONY: all run all-run clean
