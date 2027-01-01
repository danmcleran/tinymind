# Cross-framework NN benchmark on NUCLEO-F411RE (Cortex-M4F @ 100 MHz):
# tinymind vs TensorFlow Lite for Microcontrollers (CMSIS-NN and reference
# kernels) vs emlearn. See README.md for method and results.
#
# BOARD=l031 retargets every target below at a NUCLEO-L031K6 (Cortex-M0+ @
# 32 MHz, 32 KB flash, 8 KB SRAM): own build/l031/ and results/raw_l031_*
# files, and a 32-sample MLP test set so the images fit in flash.
#
# BOARD=h753 retargets them at a NUCLEO-H753ZI (Cortex-M7 @ 400 MHz, caches
# on, 128 KB DTCM): own build/h753/ and results/raw_h753_* files; every
# SUITE runs there. `make BOARD=h753 tflm-libs` builds its TFLM libraries.
#
#   make deps                 venv (TF, emlearn, sklearn) + TFLM clone + TFLM libs
#   make host-check           tinymind int8 outputs reproduce the expected hashes
#   make host-bench           time tinymind on the build host, scalar and each x86
#                             SIMD backend the CPU supports -> results/host_x86.txt
#   make host-bench-tflm      time TFLM on the build host, reference and CMSIS-NN
#                             kernels, O2 and O3 -> results/host_x86_tflm.txt
#                             (builds TFLM's x86 Linux libraries on first use)
#   make LEVEL=O2|O3          build every image into build/<LEVEL>/
#   make LEVEL=O2|O3 run      flash + capture each image -> results/raw_<LEVEL>.txt
#   make LEVEL=.. IMG=x run1  flash + capture one image
#   make probe                bisect the minimum TFLM tensor arena on the board
#   make BOARD=l031 fit       flash/RAM the images that do not fit the L031 would need
#   make stlink               list attached ST-LINK probes and which one is used
#   make models               regenerate gen/out/ (needs the venv)
#
# TOOLCHAIN=clang builds the tinymind images (tm_*) with clang++ through
# ./clang-arm-cxx, which passes -munaligned-access where the core has it (see
# there); TFLM and emlearn stay on GCC and are left out. It has its own build
# dirs (<B>-clang) and results files (raw_*_clang.txt):
#   make TOOLCHAIN=clang LEVEL=O3 run
#   make TOOLCHAIN=clang SUITE=mlperf LEVEL=O3 run
#
# SUITE=mlperf (F411 only) swaps the image set for the MLPerf Tiny reference
# keyword spotting and image classification models, run by tinymind and TFLM:
#   make mlperf-models        fetch the pinned models, generate gen/mlperf/ (venv)
#   make host-check-mlperf    tinymind outputs reproduce the expected hashes
#   make SUITE=mlperf LEVEL=O3 run   -> results/raw_mlperf_<LEVEL>.txt
# gen/mlperf/ is derived from Apache-2.0 MLCommons models and is not committed.
#
# SUITE=person (F411 only) runs TFLite Micro's person detection model (from
# the TFLM tree `make deps` checks out) with tinymind's three arena plans
# (default, overlap=all, row-streamed) and with TFLM:
#   make person-models        generate gen/person/ (venv)
#   make host-check-person    every tinymind plan reproduces the expected hash
#   make SUITE=person LEVEL=O3 run   -> results/raw_person_<LEVEL>.txt
# gen/person/ is derived from an Apache-2.0 TensorFlow model and is not committed.
#
# SUITE=eeg runs the EEGNet of examples/tflite_eegnet_int8 (motor imagery EEG), in
# the published layer order and with the electrodes combined first, on the
# example's 20 test trials. Its models and headers are committed there.
#   make SUITE=eeg LEVEL=O3 run      -> results/raw_eeg_<LEVEL>.txt
#
# SUITE=ecg runs the heartbeat classifier of examples/tflite_ecg_int8 on the
# example's 60 test beats, on every board. The L031 runs the first 12, and
# tinymind only: TFLM does not fit, and `fit` reports what it would need.
#   make SUITE=ecg LEVEL=O3 run      -> results/raw_ecg_<LEVEL>.txt
#
# LEVEL applies to every framework at once: tinymind and emlearn translation
# units get -O2/-O3; TFLM links libs built with its default release flags
# (O2: kernels -O2, core -Os) or with every level forced to -O3 (O3).
#
# Lives outside examples/: the top-level build and check-clang-examples build
# every Makefile under examples/ with the host compiler, and this one targets Arm.

LEVEL   ?= O2
BOARD   ?= f411
TM      ?= ../..
TFLM    ?= tflite-micro
TFLM_REV ?= 18811372beeed5d8a05f9b356f079a369c099540
PY      ?= .venv/bin/python
ifeq ($(LEVEL),O3)
  OPT := -O3
  TFLM_GEN := $(TFLM)/gen_o3
else
  OPT := -O2
  TFLM_GEN := $(TFLM)/gen
endif
TFLM_ARCH_f411 := cortex-m4+fp
TFLM_ARCH_l031 := cortex-m0plus
TFLM_ARCH_h753 := cortex-m7+fp
TFLM_ARCH  := $(TFLM_ARCH_$(BOARD))
TFLM_CMSIS := $(TFLM_GEN)/cortex_m_generic_$(TFLM_ARCH)_release_cmsis_nn_gcc/lib/libtensorflow-microlite.a
TFLM_REF   := $(TFLM_GEN)/cortex_m_generic_$(TFLM_ARCH)_release_gcc/lib/libtensorflow-microlite.a
TFLM_LOGS  := $(TFLM_GEN)/cortex_m_generic_$(TFLM_ARCH)_release_with_logs_cmsis_nn_gcc/lib/libtensorflow-microlite.a
EML_INC ?= $(shell $(PY) -I -c "import emlearn; print(emlearn.includedir)" 2>/dev/null)

ifeq ($(BOARD),f411)
  CPU      = -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16
  BOARD_SRC = board/board.cpp
  LDSCRIPT = board/stm32f411re.ld
  OCD_TARGET = target/stm32f4x.cfg
  B       := build/$(LEVEL)
  RAW      = results/raw_$(LEVEL).txt
  DATA_INC =
  BOARD_DEFS =
else ifeq ($(BOARD),l031)
  CPU      = -mcpu=cortex-m0plus -mthumb -mfloat-abi=soft
  BOARD_SRC = board/board_l031k6.cpp
  LDSCRIPT = board/stm32l031k6.ld
  OCD_TARGET = target/stm32l0.cfg
  B       := build/l031/$(LEVEL)
  RAW      = results/raw_l031_$(LEVEL).txt
  # 360 MLP samples are 23 KB of int8 inputs (92 KB as float) alone; keep the
  # first 32, so the float emlearn image fits too.
  MLP_SUBSET = 32
  FLASH_BYTES = 32768
  RAM_BYTES = 8192
  DATA_INC = -I$(B)/data
  BOARD_DEFS = -DBENCH_SMALL_RAM
else ifeq ($(BOARD),h753)
  # NUCLEO-H753ZI: Cortex-M7 at 400 MHz, double-precision FPU (FPv5-D16),
  # caches on, .data/.bss/stack in the 128 KB DTCM (board/board_h753zi.cpp).
  CPU      = -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16
  BOARD_SRC = board/board_h753zi.cpp
  LDSCRIPT = board/stm32h753zi.ld
  # The plain stm32h7x.cfg maps bank 1 only; an image past 1 MB runs into bank 2.
  OCD_TARGET = target/stm32h7x_dual_bank.cfg
  B       := build/h753/$(LEVEL)
  RAW      = results/raw_h753_$(LEVEL).txt
  DATA_INC =
  BOARD_DEFS =
else
  $(error BOARD must be f411, l031 or h753)
endif

SUITE ?= default
ifneq ($(filter $(SUITE),mlperf person eeg ecg),)
  ifeq ($(BOARD)-$(filter $(SUITE),ecg),l031-)
    $(error SUITE=$(SUITE) runs on the F411 and the H753 only: no such model fits the L031's 32 KB of flash and 8 KB of RAM)
  endif
  ifeq ($(BOARD),f411)
    B   := build/$(SUITE)/$(LEVEL)
    RAW  = results/raw_$(SUITE)_$(LEVEL).txt
  else
    B   := build/$(BOARD)/$(SUITE)/$(LEVEL)
    RAW  = results/raw_$(BOARD)_$(SUITE)_$(LEVEL).txt
  endif
else ifneq ($(SUITE),default)
  $(error SUITE must be default, mlperf, person, eeg or ecg)
endif

TOOLCHAIN ?= gcc
ifeq ($(TOOLCHAIN),clang)
  B   := $(B)-clang
  RAW := $(basename $(RAW))_clang.txt
else ifneq ($(TOOLCHAIN),gcc)
  $(error TOOLCHAIN must be gcc or clang)
endif

# ROUNDING=single builds the tinymind images with TINYMIND_SINGLE_ROUNDING=1, in
# build directories and results files of their own (raw_*_single.txt). TFLM
# (TFLM_REV) and emlearn round twice and are left out, and the output hashes
# are other ones: `make host-check ROUNDING=single` prints the host's.
ROUNDING ?= double
ifeq ($(ROUNDING),single)
  B   := $(B)-single
  RAW := $(basename $(RAW))_single.txt
else ifneq ($(ROUNDING),double)
  $(error ROUNDING must be double or single)
endif

# Which ST-LINK to flash and read. With one probe attached it is found on its
# own; with several, STLINK=<serial> picks one (`make stlink` lists them), on
# the command line, in the environment, or in an untracked local.mk (which can
# also hold one STLINK_<board> per board, used when STLINK is unset). Both
# openocd and the VCP port follow the serial, so the two cannot disagree and
# replugging (which renumbers /dev/ttyACM*) does not matter.
-include local.mk
STLINK ?= $(STLINK_$(BOARD))
# ST-LINK/V2-1 probes (the F411's and L031's) name their port ..._STLink_<serial>,
# the STLINK-V3 (the H753's) ..._STLINK-V3_<serial>.
STLINK_VCPS := $(sort $(wildcard /dev/serial/by-id/usb-STMicroelectronics_*_STLink_*-if02 \
                                 /dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_*-if02))
STLINK_ALL  := $(foreach v,$(STLINK_VCPS),$(lastword $(subst _, ,$(v:%-if02=%))))
ifeq ($(STLINK),)
  ifeq ($(words $(STLINK_ALL)),1)
    STLINK := $(STLINK_ALL)
  endif
endif
PORT    ?= $(firstword $(filter %_$(STLINK)-if02,$(STLINK_VCPS)))

CXX  = arm-none-eabi-g++
CC   = arm-none-eabi-gcc
# Compiler for the tinymind images only.
ifeq ($(TOOLCHAIN),clang)
  TM_CXX = ./clang-arm-cxx
else
  TM_CXX = $(CXX)
endif
SIZE = arm-none-eabi-size
COMMON = $(CPU) $(OPT) -g -ffunction-sections -fdata-sections -Wall -Wextra -Werror
CXXFLAGS = $(COMMON) -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit
CFLAGS   = $(COMMON) -std=c99
INC  = -Iboard -Ifw $(DATA_INC) -Igen/out -Igen/mlperf -Igen/person $(EXAMPLE_INC) $(BOARD_DEFS)
LD   = -Lboard -T $(LDSCRIPT) -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections
HARNESS = $(BOARD_SRC) fw/harness.cpp

EEG      = $(TM)/examples/tflite_eegnet_int8
ECG      = $(TM)/examples/tflite_ecg_int8
ifeq ($(SUITE),eeg)
  EXAMPLE_INC = -I$(EEG) -Igen/eeg
else ifeq ($(SUITE),ecg)
  EXAMPLE_INC = -I$(ECG) -Igen/ecg
  ifeq ($(BOARD),l031)
    # 60 beats are 9.9 KB of int8 inputs.
    BOARD_DEFS += -DECG_BEATS=12
  endif
endif
ROUNDING_DEF = $(if $(filter single,$(ROUNDING)),-DTINYMIND_SINGLE_ROUNDING=1)
TM_INC   = -I$(TM)/cpp -I$(TM)/cpp/include -I$(TM)/include -DTINYMIND_ENABLE_QUANTIZATION=1 $(ROUNDING_DEF)
DSP      = -DTINYMIND_ENABLE_SIMD_ARM_DSP=1
TFLM_INC = -isystem $(TFLM) -isystem $(TFLM)/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include \
           -isystem $(TFLM)/tensorflow/lite/micro/tools/make/downloads/gemmlowp \
           -DTF_LITE_STRIP_ERROR_STRINGS -DNDEBUG -funsigned-char

ifeq ($(SUITE),mlperf)
IMAGES = baseline \
  tm_mlperf_kws tm_mlperf_kws_dsp tflm_cmsis_mlperf_kws_int8 tflm_ref_mlperf_kws_int8 \
  tm_mlperf_ic tm_mlperf_ic_dsp tflm_cmsis_mlperf_ic_int8 tflm_ref_mlperf_ic_int8 \
  tm_mlperf_sww tm_mlperf_sww_dsp tm_mlperf_sww_stream tm_mlperf_sww_stream_dsp \
  tflm_cmsis_mlperf_sww_int8 tflm_ref_mlperf_sww_int8
PROF_IMAGES = tm_mlperf_kws_prof tm_mlperf_kws_dsp_prof tflm_cmsis_mlperf_kws_int8_prof \
  tm_mlperf_ic_prof tm_mlperf_ic_dsp_prof tflm_cmsis_mlperf_ic_int8_prof \
  tm_mlperf_sww_dsp_prof tm_mlperf_sww_stream_dsp_prof tflm_cmsis_mlperf_sww_int8_prof
else ifeq ($(SUITE),person)
IMAGES = baseline \
  tm_person tm_person_dsp tm_person_all tm_person_all_dsp tm_person_rows tm_person_rows_dsp \
  tflm_cmsis_person_int8 tflm_ref_person_int8
PROF_IMAGES = tm_person_dsp_prof tm_person_rows_dsp_prof tflm_cmsis_person_int8_prof
else ifeq ($(SUITE),eeg)
IMAGES = baseline \
  tm_eeg tm_eeg_dsp tflm_cmsis_eeg_int8 tflm_ref_eeg_int8 \
  tm_eeg_swapped tm_eeg_swapped_dsp tflm_cmsis_eeg_swapped_int8 tflm_ref_eeg_swapped_int8
PROF_IMAGES = tm_eeg_dsp_prof tflm_cmsis_eeg_int8_prof tm_eeg_swapped_dsp_prof tflm_cmsis_eeg_swapped_int8_prof
else ifeq ($(SUITE)-$(BOARD),ecg-l031)
IMAGES = baseline tm_ecg
PROF_IMAGES = tm_ecg_prof
FIT_IMAGES = tflm_cmsis_ecg_int8 tflm_ref_ecg_int8
else ifeq ($(SUITE),ecg)
IMAGES = baseline tm_ecg tm_ecg_dsp tflm_cmsis_ecg_int8 tflm_ref_ecg_int8
PROF_IMAGES = tm_ecg_prof tm_ecg_dsp_prof tflm_cmsis_ecg_int8_prof
else ifneq ($(filter $(BOARD),f411 h753),)
IMAGES = baseline \
  tm_mlp tm_mlp_dsp tm_kws tm_kws_dsp \
  tflm_cmsis_mlp_int8 tflm_ref_mlp_int8 tflm_cmsis_mlp_f32 \
  tflm_cmsis_kws_int8 tflm_ref_kws_int8 tflm_cmsis_kws_f32 \
  eml_mlp
PROF_IMAGES = tm_mlp_prof tm_mlp_dsp_prof tm_kws_prof tm_kws_dsp_prof \
  tflm_cmsis_mlp_int8_prof tflm_cmsis_kws_int8_prof
else
# ARMv6-M has no SMLAD, so no +dsp images (the ARM_DSP gate #errors there).
# tm_rf / eml_rf_*: integer random forest, the one model emlearn also runs
# integer-only (it has no int8 MLP); see gen/make_trees.py. tm_rf walks the
# QTreeNode pool; tm_rf_inline{,_u8} expand it at compile time (QStaticDecisionTree);
# tm_rf_compact{,_u8} walk a packed copy built at compile time (QTreeCompactEval).
IMAGES = baseline tm_mlp tm_kws eml_mlp tm_rf tm_rf_inline tm_rf_inline_u8 tm_rf_compact tm_rf_compact_u8 \
  eml_rf_inline eml_rf_loadable
PROF_IMAGES = tm_mlp_prof tm_kws_prof
# Images that do not fit the L031. `make BOARD=l031 fit` links them against an
# unbounded memory map (board/unbounded.ld) to report what they would need.
FIT_IMAGES = tflm_cmsis_mlp_int8 tflm_ref_mlp_int8 tflm_cmsis_mlp_f32 \
  tflm_cmsis_kws_int8 tflm_ref_kws_int8 tflm_cmsis_kws_f32
endif

# Smallest tensor arena AllocateTensors() accepts, bisected on the board with
# `make probe` (arena_used_bytes() under-reports it by 100-300 B).
ARENA_tflm_cmsis_mlp_int8 = 1680
ARENA_tflm_ref_mlp_int8   = 1584
ARENA_tflm_cmsis_mlp_f32  = 1200
ARENA_tflm_cmsis_kws_int8 = 4800
ARENA_tflm_ref_kws_int8   = 4736
ARENA_tflm_cmsis_kws_f32  = 14112
ARENA_tflm_cmsis_mlperf_kws_int8 = 22832
ARENA_tflm_ref_mlperf_kws_int8   = 22784
ARENA_tflm_cmsis_mlperf_ic_int8  = 55008
ARENA_tflm_ref_mlperf_ic_int8    = 54352
ARENA_tflm_cmsis_mlperf_sww_int8 = 16608
ARENA_tflm_ref_mlperf_sww_int8   = 15280
ARENA_tflm_cmsis_person_int8 = 82320
ARENA_tflm_ref_person_int8   = 82304
ARENA_tflm_cmsis_eeg_int8         = 40032
ARENA_tflm_ref_eeg_int8           = 39776
ARENA_tflm_cmsis_eeg_swapped_int8 = 17008
ARENA_tflm_ref_eeg_swapped_int8   = 16928
ARENA_tflm_cmsis_ecg_int8 = 6816
ARENA_tflm_ref_ecg_int8   = 6304

ifeq ($(TOOLCHAIN),clang)
  IMAGES      := $(filter tm_%,$(IMAGES))
  PROF_IMAGES := $(filter tm_%,$(PROF_IMAGES))
  FIT_IMAGES  :=
endif

ifeq ($(ROUNDING),single)
  IMAGES      := $(filter tm_%,$(IMAGES))
  PROF_IMAGES := $(filter tm_%,$(PROF_IMAGES))
  FIT_IMAGES  :=
endif

all: $(IMAGES:%=$(B)/%.elf) $(PROF_IMAGES:%=$(B)/%.elf)

$(B):
	mkdir -p $@

ifdef MLP_SUBSET
$(B)/data/%_data.h: gen/out/%_data.h gen/subset.py
	@mkdir -p $(@D)
	python3 -I gen/subset.py $< $@ $(MLP_SUBSET)
DATA_DEPS = $(B)/data/mlp_data.h $(B)/data/rf_data.h
endif

# emlearn's generated MLP ends in softmax; patch it to identity so it returns
# logits like the other backends (argmax is unchanged).
$(B)/mlp_emlearn_logits.h: gen/out/mlp_emlearn.h | $(B) $(DATA_DEPS)
	sed 's/EmlNetActivationSoftmax/EmlNetActivationIdentity/' $< > $@

$(B)/baseline.elf: fw/be_baseline.cpp $(HARNESS) | $(B) $(DATA_DEPS)
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $^ $(LD)

# Every tinymind image depends on the library and generated headers, so a
# header change rebuilds it. Without this an image built before a cpp/ edit is
# silently re-flashed and re-measured. -MMD cannot do it here: one compile+link
# command per image keeps only the last source's dependencies. Coarse (any
# header rebuilds every tinymind image), but it cannot go stale. Recipes pass
# only the sources ($(SOURCES_OF)) to the compiler.
TM_HDRS = $(shell find $(TM)/cpp $(TM)/include -name '*.hpp' -o -name '*.h') $(wildcard gen/out/*.hpp gen/out/*.h fw/*.hpp)
ifeq ($(SUITE),mlperf)
  MLPERF_GEN = $(foreach m,kws ic,gen/mlperf/mlperf_$(m)_tinymind.hpp gen/mlperf/mlperf_$(m)_tflite_int8.h gen/mlperf/mlperf_$(m)_data.h) \
    $(foreach f,weights.hpp model.hpp stream.hpp tflite_int8.h data.h,gen/mlperf/mlperf_sww_$(f))
  TM_HDRS += $(MLPERF_GEN)
endif
ifeq ($(SUITE),person)
  PERSON_GEN = $(foreach f,weights.hpp model.hpp all.hpp rows.hpp tflite_int8.h data.h,gen/person/person_$(f))
  TM_HDRS += $(PERSON_GEN)
endif
ifeq ($(SUITE),eeg)
  EEG_GEN = $(EEG)/reference.hpp gen/eeg/eeg_published_tflite_int8.h gen/eeg/eeg_swapped_tflite_int8.h
  TM_HDRS += $(wildcard $(EEG)/*.hpp)
endif
ifeq ($(SUITE),ecg)
  ECG_GEN = $(ECG)/reference.hpp gen/ecg/ecg_tflite_int8.h
  TM_HDRS += $(wildcard $(ECG)/*.hpp)
endif
SOURCES_OF = $(filter %.c %.cpp,$(1))

# $(1)=image $(2)=extra defines
define tm_rule
$(B)/$(1).elf: fw/be_tinymind.cpp $$(HARNESS) $$(TM_HDRS) | $$(B) $$(DATA_DEPS)
	$$(TM_CXX) $$(CXXFLAGS) $$(INC) $$(TM_INC) $(2) -o $$@ $$(call SOURCES_OF,$$^) $$(LD)
endef
$(eval $(call tm_rule,tm_mlp,-DMODEL_MLP))
$(eval $(call tm_rule,tm_mlp_dsp,-DMODEL_MLP $(DSP)))
$(eval $(call tm_rule,tm_kws,-DMODEL_KWS))
$(eval $(call tm_rule,tm_kws_dsp,-DMODEL_KWS $(DSP)))
$(eval $(call tm_rule,tm_mlp_prof,-DMODEL_MLP -DPROFILE))
$(eval $(call tm_rule,tm_mlp_dsp_prof,-DMODEL_MLP $(DSP) -DPROFILE))
$(eval $(call tm_rule,tm_kws_prof,-DMODEL_KWS -DPROFILE))
$(eval $(call tm_rule,tm_kws_dsp_prof,-DMODEL_KWS $(DSP) -DPROFILE))
$(foreach m,kws ic,$(eval $(call tm_rule,tm_mlperf_$(m),-DMODEL_MLPERF_$(shell echo $(m) | tr a-z A-Z))))
$(foreach m,kws ic,$(eval $(call tm_rule,tm_mlperf_$(m)_dsp,-DMODEL_MLPERF_$(shell echo $(m) | tr a-z A-Z) $(DSP))))
$(foreach m,kws ic,$(eval $(call tm_rule,tm_mlperf_$(m)_prof,-DMODEL_MLPERF_$(shell echo $(m) | tr a-z A-Z) -DPROFILE)))
$(foreach m,kws ic,$(eval $(call tm_rule,tm_mlperf_$(m)_dsp_prof,-DMODEL_MLPERF_$(shell echo $(m) | tr a-z A-Z) $(DSP) -DPROFILE)))

# The streaming wake word model: forward() over the whole window, or step()
# over one new frame (-DSTREAM); fw/be_tinymind_sww.cpp.
define tm_sww_rule
$(B)/$(1).elf: fw/be_tinymind_sww.cpp $$(HARNESS) $$(TM_HDRS) | $$(B) $$(DATA_DEPS)
	$$(TM_CXX) $$(CXXFLAGS) $$(INC) $$(TM_INC) -DMODEL_MLPERF_SWW $(2) -o $$@ $$(call SOURCES_OF,$$^) $$(LD)
endef
$(eval $(call tm_sww_rule,tm_mlperf_sww,))
$(eval $(call tm_sww_rule,tm_mlperf_sww_dsp,$(DSP)))
$(eval $(call tm_sww_rule,tm_mlperf_sww_stream,-DSTREAM))
$(eval $(call tm_sww_rule,tm_mlperf_sww_stream_dsp,-DSTREAM $(DSP)))
$(eval $(call tm_sww_rule,tm_mlperf_sww_dsp_prof,$(DSP) -DPROFILE))
$(eval $(call tm_sww_rule,tm_mlperf_sww_stream_dsp_prof,-DSTREAM $(DSP) -DPROFILE))

# TFLite Micro's person detection model, under the three arena plans
# gen/make_person.py writes; fw/be_tinymind_person.cpp.
define tm_person_rule
$(B)/$(1).elf: fw/be_tinymind_person.cpp $$(HARNESS) $$(TM_HDRS) | $$(B) $$(DATA_DEPS)
	$$(TM_CXX) $$(CXXFLAGS) $$(INC) $$(TM_INC) -DMODEL_PERSON $(2) -o $$@ $$(call SOURCES_OF,$$^) $$(LD)
endef
$(eval $(call tm_person_rule,tm_person,))
$(eval $(call tm_person_rule,tm_person_dsp,$(DSP)))
$(eval $(call tm_person_rule,tm_person_all,-DVARIANT_ALL))
$(eval $(call tm_person_rule,tm_person_all_dsp,-DVARIANT_ALL $(DSP)))
$(eval $(call tm_person_rule,tm_person_rows,-DVARIANT_ROWS))
$(eval $(call tm_person_rule,tm_person_rows_dsp,-DVARIANT_ROWS $(DSP)))
$(eval $(call tm_person_rule,tm_person_dsp_prof,$(DSP) -DPROFILE))
$(eval $(call tm_person_rule,tm_person_rows_dsp_prof,-DVARIANT_ROWS $(DSP) -DPROFILE))

# The models of examples/tflite_eegnet_int8 and examples/tflite_ecg_int8;
# fw/be_tinymind_import.cpp.
define tm_import_rule
$(B)/$(1).elf: fw/be_tinymind_import.cpp $$(HARNESS) $$(TM_HDRS) | $$(B) $$(DATA_DEPS)
	$$(TM_CXX) $$(CXXFLAGS) $$(INC) $$(TM_INC) $(2) -o $$@ $$(call SOURCES_OF,$$^) $$(LD)
endef
$(eval $(call tm_import_rule,tm_eeg,-DMODEL_EEG))
$(eval $(call tm_import_rule,tm_eeg_dsp,-DMODEL_EEG $(DSP)))
$(eval $(call tm_import_rule,tm_eeg_dsp_prof,-DMODEL_EEG $(DSP) -DPROFILE))
$(eval $(call tm_import_rule,tm_eeg_swapped,-DMODEL_EEG -DVARIANT_SWAPPED))
$(eval $(call tm_import_rule,tm_eeg_swapped_dsp,-DMODEL_EEG -DVARIANT_SWAPPED $(DSP)))
$(eval $(call tm_import_rule,tm_eeg_swapped_dsp_prof,-DMODEL_EEG -DVARIANT_SWAPPED $(DSP) -DPROFILE))
$(eval $(call tm_import_rule,tm_ecg,-DMODEL_ECG))
$(eval $(call tm_import_rule,tm_ecg_dsp,-DMODEL_ECG $(DSP)))
$(eval $(call tm_import_rule,tm_ecg_prof,-DMODEL_ECG -DPROFILE))
$(eval $(call tm_import_rule,tm_ecg_dsp_prof,-DMODEL_ECG $(DSP) -DPROFILE))
gen/ecg/ecg_tflite_int8.h: $(ECG)/models/ecg_int8.tflite gen/flatbuffer_header.py
	@mkdir -p $(@D)
	python3 -I gen/flatbuffer_header.py $< ecg_int8_tflite $@
gen/eeg/eeg_%_tflite_int8.h: $(EEG)/models/eegnet_%_int8.tflite gen/flatbuffer_header.py
	@mkdir -p $(@D)
	python3 -I gen/flatbuffer_header.py $< eeg_$*_int8_tflite $@

# The MLPerf and person headers are generated, not committed: say how to get them.
gen/mlperf/%:
	@echo "gen/mlperf/$* is missing: run 'make mlperf-models' first"; exit 1
gen/person/%:
	@echo "gen/person/$* is missing: run 'make person-models' first"; exit 1

# $(1)=image $(2)=lib $(3)=defines $(4)=kernels tag $(5)=extra prerequisites (not linked)
# Images also depend on this Makefile: it holds each image's ARENA_ size and flags,
# and an edit to either must not leave a stale binary to be re-measured.
define tflm_rule
$(B)/$(1).elf: fw/be_tflm.cpp $$(HARNESS) $(2) $(5) Makefile | $$(B) $$(DATA_DEPS)
	$$(CXX) $$(CXXFLAGS) $$(INC) $$(TFLM_INC) $(3) -DKERNELS_TAG='"$(4)"' -DARENA_BYTES=$$(ARENA_$(1)) -o $$@ fw/be_tflm.cpp $$(HARNESS) $(2) -lm $$(LD)
$(B)/$(1)_prof.elf: fw/be_tflm.cpp $$(HARNESS) $$(TFLM_LOGS) $(5) Makefile | $$(B) $$(DATA_DEPS)
	$$(CXX) $$(CXXFLAGS) $$(INC) $$(TFLM_INC) -UTF_LITE_STRIP_ERROR_STRINGS -DPROFILE $(3) -DKERNELS_TAG='"$(4)"' -DARENA_BYTES=$$(ARENA_$(1)) -o $$@ fw/be_tflm.cpp $$(HARNESS) $$(TFLM_LOGS) -lm $$(LD)
$(B)/$(1)_probe.elf: fw/be_tflm.cpp $$(HARNESS) $(2) $(5) Makefile | $$(B) $$(DATA_DEPS)
	$$(CXX) $$(CXXFLAGS) $$(INC) $$(TFLM_INC) -DARENA_PROBE $(3) -DKERNELS_TAG='"$(4)"' -DARENA_BYTES=$$(PROBE_ARENA) -o $$@ fw/be_tflm.cpp $$(HARNESS) $(2) -lm $$(LD)
endef
$(eval $(call tflm_rule,tflm_cmsis_mlp_int8,$(TFLM_CMSIS),-DMODEL_MLP,+cmsis))
$(eval $(call tflm_rule,tflm_ref_mlp_int8,$(TFLM_REF),-DMODEL_MLP,+ref))
$(eval $(call tflm_rule,tflm_cmsis_mlp_f32,$(TFLM_CMSIS),-DMODEL_MLP -DDTYPE_F32,+cmsis))
$(eval $(call tflm_rule,tflm_cmsis_kws_int8,$(TFLM_CMSIS),-DMODEL_KWS,+cmsis))
$(eval $(call tflm_rule,tflm_ref_kws_int8,$(TFLM_REF),-DMODEL_KWS,+ref))
$(eval $(call tflm_rule,tflm_cmsis_kws_f32,$(TFLM_CMSIS),-DMODEL_KWS -DDTYPE_F32,+cmsis))
$(eval $(call tflm_rule,tflm_cmsis_mlperf_kws_int8,$(TFLM_CMSIS),-DMODEL_MLPERF_KWS,+cmsis,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_ref_mlperf_kws_int8,$(TFLM_REF),-DMODEL_MLPERF_KWS,+ref,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_mlperf_sww_int8,$(TFLM_CMSIS),-DMODEL_MLPERF_SWW,+cmsis,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_ref_mlperf_sww_int8,$(TFLM_REF),-DMODEL_MLPERF_SWW,+ref,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_mlperf_ic_int8,$(TFLM_CMSIS),-DMODEL_MLPERF_IC,+cmsis,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_ref_mlperf_ic_int8,$(TFLM_REF),-DMODEL_MLPERF_IC,+ref,$(MLPERF_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_person_int8,$(TFLM_CMSIS),-DMODEL_PERSON,+cmsis,$(PERSON_GEN)))
$(eval $(call tflm_rule,tflm_ref_person_int8,$(TFLM_REF),-DMODEL_PERSON,+ref,$(PERSON_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_eeg_int8,$(TFLM_CMSIS),-DMODEL_EEG,+cmsis,$(EEG_GEN)))
$(eval $(call tflm_rule,tflm_ref_eeg_int8,$(TFLM_REF),-DMODEL_EEG,+ref,$(EEG_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_eeg_swapped_int8,$(TFLM_CMSIS),-DMODEL_EEG -DVARIANT_SWAPPED,+cmsis,$(EEG_GEN)))
$(eval $(call tflm_rule,tflm_ref_eeg_swapped_int8,$(TFLM_REF),-DMODEL_EEG -DVARIANT_SWAPPED,+ref,$(EEG_GEN)))
$(eval $(call tflm_rule,tflm_cmsis_ecg_int8,$(TFLM_CMSIS),-DMODEL_ECG,+cmsis,$(ECG_GEN)))
$(eval $(call tflm_rule,tflm_ref_ecg_int8,$(TFLM_REF),-DMODEL_ECG,+ref,$(ECG_GEN)))

# $(1)=image $(2)=extra defines
define tm_rf_rule
$(B)/$(1).elf: fw/be_tinymind_rf.cpp $$(HARNESS) $$(TM_HDRS) | $$(B) $$(DATA_DEPS)
	$$(TM_CXX) $$(CXXFLAGS) $$(INC) $$(TM_INC) $(2) -o $$@ $$(call SOURCES_OF,$$^) $$(LD)
endef
$(eval $(call tm_rf_rule,tm_rf,))
$(eval $(call tm_rf_rule,tm_rf_inline,-DTM_RF_INLINE))
$(eval $(call tm_rf_rule,tm_rf_inline_u8,-DTM_RF_INLINE -DTM_RF_U8))
$(eval $(call tm_rf_rule,tm_rf_compact,-DTM_RF_INLINE -DTM_RF_COMPACT))
$(eval $(call tm_rf_rule,tm_rf_compact_u8,-DTM_RF_INLINE -DTM_RF_COMPACT -DTM_RF_U8))

# $(1)=image $(2)=extra defines
define eml_rf_rule
$(B)/$(1).o: fw/be_emlearn_rf.c | $$(B) $$(DATA_DEPS)
	@test -n "$$(EML_INC)" || { echo "emlearn not found: run 'make deps' or pass EML_INC=<emlearn include dir>"; exit 1; }
	$$(CC) $$(CFLAGS) $$(INC) -isystem $$(EML_INC) $(2) -c -o $$@ $$<
$(B)/$(1).elf: $(B)/$(1).o $$(HARNESS) | $$(B)
	$$(CXX) $$(CXXFLAGS) $$(INC) -o $$@ $$^ $$(LD)
endef
$(eval $(call eml_rf_rule,eml_rf_inline,))
$(eval $(call eml_rf_rule,eml_rf_loadable,-DEML_RF_LOADABLE))

$(B)/eml_mlp.o: fw/be_emlearn.c $(B)/mlp_emlearn_logits.h | $(B) $(DATA_DEPS)
	@test -n "$(EML_INC)" || { echo "emlearn not found: run 'make deps' or pass EML_INC=<emlearn include dir>"; exit 1; }
	$(CC) $(CFLAGS) $(INC) -I$(B) -isystem $(EML_INC) -c -o $@ $<
$(B)/eml_mlp.elf: $(B)/eml_mlp.o $(HARNESS) | $(B) $(DATA_DEPS)
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $^ -lm $(LD)

OPENOCD = openocd -f interface/stlink.cfg -c "adapter serial $(STLINK)" -f $(OCD_TARGET)

stlink:
	@for v in $(STLINK_VCPS); do s=$${v%-if02}; echo "$${s##*_} $$(readlink -f $$v)"; done
	@echo "using: $(if $(STLINK),$(STLINK) on $(PORT),none)"

# Refuse to guess: with no probe, or several and no STLINK, any flash could hit the wrong board.
stlink-check:
	@test -n "$(STLINK)" || { echo "no ST-LINK selected: $(words $(STLINK_ALL)) attached ($(STLINK_ALL)); pass STLINK=<serial>"; exit 1; }
	@test -n "$(PORT)" || { echo "no VCP found for ST-LINK $(STLINK); check 'make stlink'"; exit 1; }

# Seconds to wait for an image's report. Capture stops at the end marker, so
# this only bounds a hung run; TFLM's reference kernels on the MLPerf image
# classification model take about 90 seconds.
CAPTURE_MAX ?= 180

run1: stlink-check
	@mkdir -p results
	@$(OPENOCD) -c "program $(B)/$(IMG).elf verify exit" >/dev/null 2>&1 || \
	  { echo "flashing $(IMG) via ST-LINK $(STLINK) failed: is that probe on the $(BOARD)?"; exit 1; }
	-fuser -k $(PORT) >/dev/null 2>&1; stty -F $(PORT) 115200 raw -echo
	( timeout $(CAPTURE_MAX) cat $(PORT) > $(B)/$(IMG).raw & ) ; sleep 0.5 ; \
	  $(OPENOCD) -c "init; reset run; shutdown" >/dev/null 2>&1 ; \
	  n=0; until tr -d '\r' < $(B)/$(IMG).raw | grep -q '^# end bench' || [ $$n -ge $$((2 * $(CAPTURE_MAX))) ]; do sleep 0.5; n=$$((n + 1)); done; \
	  fuser -k $(PORT) >/dev/null 2>&1; true
	tr -d '\r' < $(B)/$(IMG).raw | sed -n '/^# begin bench/,/^# end bench/p' > $(B)/$(IMG).txt
	@grep -q '^# end bench' $(B)/$(IMG).txt || { echo "capture failed for $(IMG)"; exit 1; }
	@cat $(B)/$(IMG).txt

run: all stlink-check
	@rm -f $(RAW)
	@for i in $(IMAGES) $(PROF_IMAGES); do $(MAKE) -s BOARD=$(BOARD) SUITE=$(SUITE) LEVEL=$(LEVEL) STLINK=$(STLINK) IMG=$$i run1 > /dev/null && \
	  { echo "level=$(LEVEL)"; echo "image=$$i"; cat $(B)/$$i.txt; } >> $(RAW) || exit 1; done
	@for i in $(IMAGES); do $(call size_line,$(B)/$$i.elf,$$i,); done >> $(RAW)
ifdef FIT_IMAGES
	@$(MAKE) -s BOARD=$(BOARD) SUITE=$(SUITE) LEVEL=$(LEVEL) fit >> $(RAW)
endif

# $(1)=elf $(2)=image name $(3)=extra awk printf suffix
size_line = $(SIZE) -A $(1) | awk -v n=$(2) '/^\.(isr_vector|text|rodata|ARM|init_array|data|bss)/{s[$$1]+=$$2} END{printf "size image=%s flash=%d ram=%d$(3)\n", n, s[".isr_vector"]+s[".text"]+s[".rodata"]+s[".ARM.exidx"]+s[".init_array"]+s[".data"], s[".data"]+s[".bss"]}'

# Same images, same flags, linked with no memory limit: flash and static RAM
# they would need. TFLM's tensor arena is part of .bss, so it is counted.
FB := $(B)/fit
fit: $(FIT_IMAGES:%=$(FB)/%.elf)
	@for i in $(FIT_IMAGES); do $(call size_line,$(FB)/$$i.elf,$$i,) | \
	  awk '{split($$3,f,"="); split($$4,r,"="); print $$0 " fits=" (f[2] <= $(FLASH_BYTES) && r[2] <= $(RAM_BYTES) ? "yes" : "no")}'; done
$(FB)/%.elf: | $(B) $(DATA_DEPS)
	@mkdir -p $(FB)
	$(MAKE) -s BOARD=$(BOARD) SUITE=$(SUITE) LEVEL=$(LEVEL) B=$(FB) LDSCRIPT=board/unbounded.ld DATA_INC="$(DATA_INC)" $@

ifeq ($(SUITE),mlperf)
PROBES = tflm_cmsis_mlperf_kws_int8 tflm_ref_mlperf_kws_int8 tflm_cmsis_mlperf_ic_int8 tflm_ref_mlperf_ic_int8 \
  tflm_cmsis_mlperf_sww_int8 tflm_ref_mlperf_sww_int8
PROBE_ARENA = 98304
else ifeq ($(SUITE),person)
PROBES = tflm_cmsis_person_int8 tflm_ref_person_int8
PROBE_ARENA = 110592
else ifeq ($(SUITE),eeg)
PROBES = tflm_cmsis_eeg_int8 tflm_ref_eeg_int8 tflm_cmsis_eeg_swapped_int8 tflm_ref_eeg_swapped_int8
PROBE_ARENA = 98304
else ifeq ($(SUITE),ecg)
PROBES = tflm_cmsis_ecg_int8 tflm_ref_ecg_int8
PROBE_ARENA = 32768
else
PROBES = tflm_cmsis_mlp_int8 tflm_ref_mlp_int8 tflm_cmsis_mlp_f32 tflm_cmsis_kws_int8 tflm_ref_kws_int8 tflm_cmsis_kws_f32
PROBE_ARENA = 32768
endif
probe: $(PROBES:%=$(B)/%_probe.elf) stlink-check
	@for i in $(PROBES); do $(MAKE) -s BOARD=$(BOARD) SUITE=$(SUITE) LEVEL=$(LEVEL) STLINK=$(STLINK) IMG=$${i}_probe run1 | grep -E "^(name|arena_used|setup_rc)"; done

# The expected hashes in the headers are those of double rounding.
HOST_CHECK_END = $(if $(filter single,$(ROUNDING)),|| echo "(expected hashes are double rounding's)")

host-check:
	@mkdir -p build
	g++ -std=c++17 -O2 -Wall -Wextra -Werror -DTINYMIND_ENABLE_QUANTIZATION=1 $(ROUNDING_DEF) -Ifw -Igen/out \
	    -I$(TM)/cpp -I$(TM)/cpp/include -I$(TM)/include host/tm_check.cpp -o build/tm_check
	./build/tm_check $(HOST_CHECK_END)

# Host timing of the same generated models, once per x86 SIMD backend and
# level. Gates are cumulative, as in a build for a CPU that has them all.
# Every backend is compiled; one the CPU lacks (per /proc/cpuinfo) is skipped
# rather than run, since it would die on an illegal instruction. HOST_PIN pins
# each run to one core when taskset is available.
HOST_CXX      ?= g++
HOST_LEVELS   ?= O2 O3
HOST_BACKENDS ?= scalar avx2 avx_vnni avx512f avx512_vnni
HOST_PIN      ?= $(shell command -v taskset >/dev/null 2>&1 && echo taskset -c 2)
HOST_FLAGS_scalar      :=
HOST_FLAGS_avx2        := -mavx2 -DTINYMIND_ENABLE_SIMD_AVX2=1
HOST_FLAGS_avx_vnni    := $(HOST_FLAGS_avx2) -mavxvnni -DTINYMIND_ENABLE_SIMD_AVX_VNNI=1
HOST_FLAGS_avx512f     := $(HOST_FLAGS_avx2) -mavx512f -mavx512bw -mavx512vl -DTINYMIND_ENABLE_SIMD_AVX512F=1
HOST_FLAGS_avx512_vnni := $(HOST_FLAGS_avx512f) -mavx512vnni -DTINYMIND_ENABLE_SIMD_AVX512_VNNI=1
HOST_CPU_scalar        :=
HOST_CPU_avx2          := avx2
HOST_CPU_avx_vnni      := avx2 avx_vnni
HOST_CPU_avx512f       := avx2 avx512f avx512bw avx512vl
HOST_CPU_avx512_vnni   := avx2 avx512f avx512bw avx512vl avx512_vnni
HB := build/host

$(HB):
	mkdir -p $@

# $(1)=level $(2)=backend
define host_rule
$(HB)/tm_host_bench_$(1)_$(2): host/tm_host_bench.cpp fw/backend.hpp Makefile gen/out/mlp_tinymind.hpp gen/out/kws_tinymind.hpp | $(HB)
	$$(HOST_CXX) -std=c++17 -$(1) -Wall -Wextra -Werror $$(HOST_FLAGS_$(2)) -DTINYMIND_ENABLE_QUANTIZATION=1 \
	    -Ifw -Igen/out -I$$(TM)/cpp -I$$(TM)/cpp/include -I$$(TM)/include $$< -o $$@
endef
$(foreach l,$(HOST_LEVELS),$(foreach b,$(HOST_BACKENDS),$(eval $(call host_rule,$(l),$(b)))))

host-bench: $(foreach l,$(HOST_LEVELS),$(foreach b,$(HOST_BACKENDS),$(HB)/tm_host_bench_$(l)_$(b)))
	@mkdir -p results
	@{ echo "cpu=$$(grep -m1 '^model name' /proc/cpuinfo | sed 's/^[^:]*: *//')"; \
	   echo "compiler=$$($(HOST_CXX) --version | head -1)"; } > results/host_x86.txt
	@for l in $(HOST_LEVELS); do for b in $(HOST_BACKENDS); do \
	  case $$b in $(foreach b,$(HOST_BACKENDS),($(b)) need='$(HOST_CPU_$(b))';;) esac; \
	  miss=""; for f in $$need; do grep -qw "$$f" /proc/cpuinfo || miss="$$miss $$f"; done; \
	  if [ -n "$$miss" ]; then r="skipped=no$$(echo $$miss | sed 's/ /,/g;s/^/:/')"; \
	  else r=$$($(HOST_PIN) ./$(HB)/tm_host_bench_$${l}_$$b) || { echo "level=$$l backend=$$b failed: $$r"; exit 1; }; fi; \
	  echo "level=$$l backend=$$b $$r" | tee -a results/host_x86.txt; \
	done; done

# TFLM on the build host: its x86 Linux libraries, built the way tflm-libs
# builds the Cortex-M ones (TFLM's release flags for O2, every level forced to
# -O3 for O3), and host/tflm_host_bench.cpp linked against each.
HOST_TFLM_KERNELS := ref cmsis
HOST_TFLM_MAKE    = $(MAKE) -C $(TFLM) -f tensorflow/lite/micro/tools/make/Makefile TARGET=linux BUILD_TYPE=release microlite
HOST_TFLM_GEN_O2  := gen
HOST_TFLM_GEN_O3  := gen_o3
HOST_TFLM_OPT_ref   :=
HOST_TFLM_OPT_cmsis := OPTIMIZED_KERNEL_DIR=cmsis_nn
HOST_TFLM_LEVEL_O2  :=
HOST_TFLM_LEVEL_O3  := $(TFLM_O3)
host_tflm_lib = $(TFLM)/$(HOST_TFLM_GEN_$(1))/linux_x86_64_release$(if $(filter cmsis,$(2)),_cmsis_nn)_gcc/lib/libtensorflow-microlite.a

# $(1)=level $(2)=kernels
define host_tflm_rule
$(call host_tflm_lib,$(1),$(2)):
	$$(HOST_TFLM_MAKE) $$(HOST_TFLM_LEVEL_$(1)) $$(HOST_TFLM_OPT_$(2))
$(HB)/tflm_host_bench_$(1)_$(2): host/tflm_host_bench.cpp fw/backend.hpp Makefile $(call host_tflm_lib,$(1),$(2)) | $(HB)
	$$(HOST_CXX) -std=c++17 -$(1) -Wall -Wextra -Werror -Ifw -Igen/out $$(TFLM_INC) $$< $(call host_tflm_lib,$(1),$(2)) -o $$@
endef
$(foreach l,$(HOST_LEVELS),$(foreach k,$(HOST_TFLM_KERNELS),$(eval $(call host_tflm_rule,$(l),$(k)))))

host-bench-tflm: $(foreach l,$(HOST_LEVELS),$(foreach k,$(HOST_TFLM_KERNELS),$(HB)/tflm_host_bench_$(l)_$(k)))
	@mkdir -p results
	@{ echo "cpu=$$(grep -m1 '^model name' /proc/cpuinfo | sed 's/^[^:]*: *//')"; \
	   echo "compiler=$$($(HOST_CXX) --version | head -1)"; echo "tflm=$(TFLM_REV)"; } > results/host_x86_tflm.txt
	@for l in $(HOST_LEVELS); do for k in $(HOST_TFLM_KERNELS); do \
	  r=$$($(HOST_PIN) ./$(HB)/tflm_host_bench_$${l}_$$k) || { echo "level=$$l kernels=$$k failed: $$r"; exit 1; }; \
	  echo "level=$$l kernels=$$k $$r" | tee -a results/host_x86_tflm.txt; \
	done; done

models:
	$(PY) -I gen/make_models.py
	$(PY) -I gen/make_trees.py

mlperf-models:
	$(PY) -I gen/make_mlperf.py

person-models:
	TFLM=$(abspath $(TFLM)) $(PY) -I gen/make_person.py

host-check-person: $(foreach f,model.hpp all.hpp rows.hpp data.h,gen/person/person_$(f))
	@mkdir -p build
	g++ -std=c++17 -O2 -Wall -Wextra -Werror -DTINYMIND_ENABLE_QUANTIZATION=1 $(ROUNDING_DEF) -Ifw -Igen/person \
	    -I$(TM)/cpp -I$(TM)/cpp/include -I$(TM)/include host/tm_check_person.cpp -o build/tm_check_person
	./build/tm_check_person $(HOST_CHECK_END)

host-check-mlperf: $(foreach m,kws ic,gen/mlperf/mlperf_$(m)_tinymind.hpp gen/mlperf/mlperf_$(m)_data.h) gen/mlperf/mlperf_sww_stream.hpp
	@mkdir -p build
	g++ -std=c++17 -O2 -Wall -Wextra -Werror -DTINYMIND_ENABLE_QUANTIZATION=1 $(ROUNDING_DEF) -Ifw -Igen/mlperf \
	    -I$(TM)/cpp -I$(TM)/cpp/include -I$(TM)/include host/tm_check_mlperf.cpp -o build/tm_check_mlperf
	./build/tm_check_mlperf $(HOST_CHECK_END)

TFLM_MAKE = $(MAKE) -C $(TFLM) -f tensorflow/lite/micro/tools/make/Makefile \
            TARGET=cortex_m_generic TARGET_ARCH=$(TFLM_ARCH) microlite
TFLM_O3   = BASE_GENDIR=gen_o3 KERNEL_OPTIMIZATION_LEVEL=-O3 \
            THIRD_PARTY_KERNEL_OPTIMIZATION_LEVEL=-O3 CORE_OPTIMIZATION_LEVEL=-O3

deps:
	test -x $(PY) || { python3 -m venv .venv && .venv/bin/pip install -q tensorflow-cpu emlearn scikit-learn numpy; }
	test -d $(TFLM) || { git clone -q https://github.com/tensorflow/tflite-micro.git $(TFLM) && git -C $(TFLM) checkout -q $(TFLM_REV); }
	$(MAKE) tflm-libs

tflm-libs:
	$(TFLM_MAKE) OPTIMIZED_KERNEL_DIR=cmsis_nn BUILD_TYPE=release
	$(TFLM_MAKE) BUILD_TYPE=release
	$(TFLM_MAKE) OPTIMIZED_KERNEL_DIR=cmsis_nn BUILD_TYPE=release_with_logs
	$(TFLM_MAKE) $(TFLM_O3) OPTIMIZED_KERNEL_DIR=cmsis_nn BUILD_TYPE=release
	$(TFLM_MAKE) $(TFLM_O3) BUILD_TYPE=release
	$(TFLM_MAKE) $(TFLM_O3) OPTIMIZED_KERNEL_DIR=cmsis_nn BUILD_TYPE=release_with_logs

clean:
	rm -rf build

.PHONY: all run run1 probe fit stlink stlink-check clean host-check host-check-mlperf host-check-person host-bench host-bench-tflm models mlperf-models person-models deps tflm-libs
