# Embedded smoke test matrix.
#
# Exercises the (FLOAT, STD, QUANT, FP16) gate matrix to catch accidental
# regressions where new code reintroduces a hosted-only or FPU-only path
# into headers used by embedded targets:
#
#   freestanding        FLOAT=0 STD=0  -- pure QValue, no <cmath>, no
#                                          <type_traits>, no <fstream>, no
#                                          <ostream>, no rand(). The tightest
#                                          configuration we ship.
#
#   no_stdlib           FLOAT=1 STD=0  -- FPU available but no C++ stdlib /
#                                          namespace std. float/double as
#                                          ValueType for forward-pass
#                                          inference, but no
#                                          AdamOptimizerFloat /
#                                          RmsPropOptimizerFloat / Xavier
#                                          (those need std::sqrt). Catches
#                                          accidental std:: leaks via
#                                          float-only paths.
#
#   no_fpu              FLOAT=0 STD=1  -- hosted but fixed-point only.
#                                          Verifies the QValue-only build
#                                          still compiles when <type_traits>
#                                          et al. are present and nothing
#                                          accidentally depends on FLOAT.
#
#   hosted              FLOAT=1 STD=1  -- equivalent to the host examples;
#                                          sanity check that the embedded
#                                          smoke source also builds with
#                                          everything available.
#
#   quant_freestanding  FLOAT=0 STD=0 QUANT=1 -- inference-only int8 path.
#                                          Exercises the parallel Q* layer
#                                          family with no float, no stdlib,
#                                          no calibration helpers. This is
#                                          the deployable target shape for
#                                          quantized models on a Cortex-M
#                                          MCU.
#
#   fp16_freestanding   FLOAT=1 STD=0 FP16=1 -- Phase 9 half-precision
#                                          storage tier plus type bridges.
#                                          Requires FPU but no C++ stdlib;
#                                          confirms tinymind_fp16.hpp and
#                                          qbridge.hpp stay free of
#                                          <cmath>/<type_traits> when the
#                                          gate is on.
#
#   int16_accum_freestanding
#                       FLOAT=0 STD=0 QUANT=1 INT16_ACCUM=1
#                                       -- Phase 12 recurrent quantization.
#                                          Exercises QLSTM with an int16
#                                          cell-state template instantiation
#                                          and QGRU at the deployable
#                                          freestanding shape; confirms the
#                                          new headers stay clear of
#                                          <cmath>/<type_traits>/stdlib.
#
#   simd_disabled       FLOAT=0 STD=0 QUANT=1 SIMD_*=0 (all)
#                                       -- Phase 14 scalar fallback regression.
#                                          Explicitly compiles with every
#                                          TINYMIND_ENABLE_SIMD_* gate off and
#                                          confirms the scalar dispatch path
#                                          still builds and runs at the
#                                          deployable freestanding shape. Locks
#                                          the invariant that callers who do
#                                          not opt into SIMD pay nothing for
#                                          Phase 14.
MKDIR=mkdir -p ./output
CC=g++
WARN=-Wall -Wextra -Werror -Wpedantic
SOURCES=embedded_smoke_test.cpp
INCLUDES=-I../../cpp -I../../cpp/include -I../../include

OUT_FREESTANDING=./output/embedded_smoke_freestanding
OUT_NO_STDLIB=./output/embedded_smoke_no_stdlib
OUT_NO_FPU=./output/embedded_smoke_no_fpu
OUT_HOSTED=./output/embedded_smoke_hosted
OUT_QUANT_FREESTANDING=./output/embedded_smoke_quant_freestanding
OUT_FP16_FREESTANDING=./output/embedded_smoke_fp16_freestanding
OUT_INT16_ACCUM_FREESTANDING=./output/embedded_smoke_int16_accum_freestanding
OUT_SIMD_DISABLED=./output/embedded_smoke_simd_disabled

.PHONY: all embedded_smoke_test freestanding no_stdlib no_fpu hosted quant_freestanding fp16_freestanding int16_accum_freestanding simd_disabled run clean

# Default target keeps the historical name pointing at the matrix build, so
# `make` from the top-level driver still does the right thing.
all: freestanding no_stdlib no_fpu hosted quant_freestanding fp16_freestanding int16_accum_freestanding simd_disabled

embedded_smoke_test: all

freestanding:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_FREESTANDING) $(SOURCES) $(INCLUDES)

no_stdlib:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_NO_STDLIB) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1

no_fpu:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_NO_FPU) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_STD=1

hosted:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_HOSTED) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1

quant_freestanding:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_QUANT_FREESTANDING) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1

fp16_freestanding:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_FP16_FREESTANDING) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_FP16=1 -DTINYMIND_ENABLE_QUANTIZATION=1

int16_accum_freestanding:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_INT16_ACCUM_FREESTANDING) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_INT16_ACCUM=1

# Phase 14 scalar-fallback corner. Explicitly nails every SIMD_* gate to
# 0 so a future change that flips a default cannot silently turn a
# scalar-only smoke build into a SIMD build.
simd_disabled:
	$(MKDIR)
	$(CC) -ggdb $(WARN) -o $(OUT_SIMD_DISABLED) $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 \
		-DTINYMIND_ENABLE_SIMD_NEON=0 -DTINYMIND_ENABLE_SIMD_NEON_DOTPROD=0 \
		-DTINYMIND_ENABLE_SIMD_NEON_FP16=0 -DTINYMIND_ENABLE_SIMD_SVE=0 \
		-DTINYMIND_ENABLE_SIMD_SVE2=0 -DTINYMIND_ENABLE_SIMD_HELIUM_MVE_I=0 \
		-DTINYMIND_ENABLE_SIMD_HELIUM_MVE_F=0 -DTINYMIND_ENABLE_SIMD_AVX2=0 \
		-DTINYMIND_ENABLE_SIMD_AVX_VNNI=0 -DTINYMIND_ENABLE_SIMD_AVX512F=0 \
		-DTINYMIND_ENABLE_SIMD_AVX512_VNNI=0 -DTINYMIND_ENABLE_SIMD_RVV=0 -DTINYMIND_ENABLE_OPENMP=0

# Freestanding header regression. With TINYMIND_ENABLE_STD=0 no header may
# include a C++ standard header beyond <cstddef>, <cstdint> and placement
# <new>, the three that Zephyr's minimal C++ library ships. The corners above
# cannot catch a leak, because the host compiler has every standard header:
# #389 added <type_traits> to qconv2d.hpp, every corner still built, and only
# the Zephyr packaging job failed. This lists the standard headers each STD=0
# corner, and the self-test that the Zephyr, PlatformIO and Arduino packages
# build, pulls in, and fails on any other.
FREESTANDING_STD_ALLOWED = cstddef|cstdint|new
SELFTEST_HDR = ../../packaging/selftest/tinymind_selftest.hpp

.PHONY: freestanding_headers
freestanding_headers:
	@check() { name=$$1; shift; \
	  deps=$$($(CC) -M "$$@" $(INCLUDES)) || { echo "FREESTANDING HEADER GATE FAIL ($$name): preprocessing failed"; exit 1; }; \
	  std=$$(printf '%s\n' $$deps | grep -E '/c\+\+/[^/]+/[a-z][a-z_]*$$' | sed 's#.*/##' | sort -u); \
	  [ -n "$$std" ] || { echo "FREESTANDING HEADER GATE FAIL ($$name): found no standard headers, so the path filter is broken"; exit 1; }; \
	  bad=$$(printf '%s\n' $$std | grep -vxE '$(FREESTANDING_STD_ALLOWED)' | tr '\n' ' '); \
	  [ -z "$$bad" ] || { echo "FREESTANDING HEADER GATE FAIL ($$name): includes $$bad with TINYMIND_ENABLE_STD=0"; exit 1; }; \
	  echo "freestanding headers ($$name): $$(echo $$std)"; }; \
	check freestanding $(SOURCES) && \
	check no_stdlib $(SOURCES) -DTINYMIND_ENABLE_FLOAT=1 && \
	check quant_freestanding $(SOURCES) -DTINYMIND_ENABLE_QUANTIZATION=1 && \
	check fp16_freestanding $(SOURCES) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_FP16=1 -DTINYMIND_ENABLE_QUANTIZATION=1 && \
	check int16_accum_freestanding $(SOURCES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_INT16_ACCUM=1 && \
	check selftest -x c++ $(SELFTEST_HDR) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_USE_TANH_8_8=1

# Phase 14 compile-failure regression. Locks the invariant that dependent
# SIMD gates without their prerequisite fail at compile time with a
# readable static_assert message. The plan calls these out explicitly:
# DOTPROD without NEON, SVE without NEON, AVX_VNNI without AVX2,
# AVX512_VNNI without AVX512F, and the Helium / NEON mutual-exclusion
# pair. On a build host that does not ship the relevant intrinsic
# headers (e.g. x86 building the NEON gates) the preprocessor errors out
# before the static_assert fires — that is still a compile failure and
# satisfies the regression.
# Marks a build that is meant to fail to compile (the prerequisite,
# qtree_, qpool_ and head_static_regressions checks below). The top-level `tidy` target drops
# every compile command carrying it from compile_commands.json: clang-tidy
# would otherwise report the planted failures as errors in the library, and
# analyse those files under flags that cannot compile.
EXPECT_FAIL = -DTINYMIND_EXPECT_COMPILE_FAILURE=1

.PHONY: simd_prereq_regressions
simd_prereq_regressions:
	@echo "[prereq] AVX_VNNI=1 without AVX2 must fail"
	@! $(CC) $(WARN) $(EXPECT_FAIL) -c $(SOURCES) -o /dev/null $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_AVX_VNNI=1 2>/dev/null
	@echo "[prereq] AVX512_VNNI=1 without AVX512F must fail"
	@! $(CC) $(WARN) $(EXPECT_FAIL) -c $(SOURCES) -o /dev/null $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_AVX512_VNNI=1 2>/dev/null
	@echo "[prereq] ARM_DSP=1 on a target without __ARM_FEATURE_DSP must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -c $(SOURCES) -o /dev/null $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 2>&1 | grep -q "requires a core with the Arm DSP extension"
	@echo "[prereq] RVV=1 on a target without __riscv_vector must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -c $(SOURCES) -o /dev/null $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_RVV=1 2>&1 | grep -q "requires a RISC-V target with vector instructions"
	@echo "[prereq] all prerequisite checks behaved as expected"

# -----------------------------------------------------------------------------
# QStaticDecisionTree / QStaticGBDT compile-time model checks (cpp/qtree.hpp).
#
# Clean, qtree_static_regressions.cpp must build at C++14 (the README floor,
# where the walk policy needs out-of-class pool definitions) and C++17, and
# both evaluation policies must agree with the run-time QDecisionTree / QGBDT
# over every int8 input pair. Each QTREE_BAD_* build plants one model defect
# that must be refused at compile time, and the diagnostic must name it, so the
# build cannot pass by failing for an unrelated reason.
QTREE_REG     = qtree_static_regressions.cpp
QTREE_REG_OUT = ./output/qtree_static_regressions

.PHONY: qtree_static_regressions
qtree_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[qtree] clean build at -std=$$std: policies agree with the run-time trees"; \
		$(CC) -std=$$std $(WARN) -o $(QTREE_REG_OUT) $(QTREE_REG) $(INCLUDES) && $(QTREE_REG_OUT) || exit 1; \
	done
	@echo "[qtree] split feature >= NumFeatures must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQTREE_BAD_FEATURE -c $(QTREE_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "a split feature is >= NumFeatures"
	@echo "[qtree] child index past the pool must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQTREE_BAD_CHILD -c $(QTREE_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "child index is out of range"
	@echo "[qtree] cyclic tree must fail inline expansion and compact packing"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQTREE_BAD_CYCLE -c $(QTREE_REG) -o /dev/null $(INCLUDES) > $(QTREE_REG_OUT).cycle.txt 2>&1; \
	  grep -q "deeper than QTreeInlineMaxDepth (or cyclic)" $(QTREE_REG_OUT).cycle.txt && \
	  grep -q "QTreeCompactEval: tree is cyclic" $(QTREE_REG_OUT).cycle.txt
	@echo "[qtree] GBDT tree_root past the pool must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQTREE_BAD_ROOT -c $(QTREE_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "tree_root index out of range"
	@echo "[qtree] GBDT tree_class >= NumClasses must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQTREE_BAD_CLASS -c $(QTREE_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "tree_class out of range"
	@echo "[qtree] all static-tree checks behaved as expected"

# -----------------------------------------------------------------------------
# QAvgPool2D / QGlobalAvgPool2D accumulator checks (cpp/qpool2d.hpp).
#
# Clean, qpool_static_regressions.cpp must build at C++14 and C++17. Each
# QPOOL_BAD_* build asks an int32_t to sum one value (or row) too many, a padded
# pool for a map without rows or columns, or a backward pass for a window it
# cannot serve, and must be refused with the message that names the layer.
QPOOL_REG     = qpool_static_regressions.cpp
QPOOL_REG_OUT = ./output/qpool_static_regressions

.PHONY: qpool_static_regressions
qpool_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[qpool] clean build at -std=$$std"; \
		$(CC) -std=$$std $(WARN) -o $(QPOOL_REG_OUT) $(QPOOL_REG) $(INCLUDES) && $(QPOOL_REG_OUT) || exit 1; \
	done
	@echo "[qpool] a global pool past its accumulator must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_GLOBAL -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QGlobalAvgPool2D: AccumType cannot hold the sum"
	@echo "[qpool] an unpadded window past its accumulator must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_WINDOW -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QAvgPool2D: AccumType cannot hold the sum"
	@echo "[qpool] a padded window past its accumulator must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_PADDED -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QAvgPool2D: AccumType cannot hold the sum"
	@echo "[qpool] a padded max pool over a map without rows must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_MAX_NO_ROWS -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QMaxPool2D: the input must have rows and columns"
	@echo "[qpool] a padded max pool over a map without columns must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_MAX_NO_COLUMNS -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QMaxPool2D: the input must have rows and columns"
	@echo "[qpool] a padded average pool over a map without rows must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_AVG_NO_ROWS -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QAvgPool2D: the input must have rows and columns"
	@echo "[qpool] a padded average pool over a map without columns must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_AVG_NO_COLUMNS -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "QAvgPool2D: the input must have rows and columns"
	@echo "[qpool] a max pool backward pass over 2^31 taps must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_MAX_BACKWARD -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "Pool backward: the window has more than"
	@echo "[qpool] an average pool backward pass over 2^31 taps must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_AVG_BACKWARD -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "Pool backward: the window has more than"
	@echo "[qpool] a backward pass with padding as large as the window must fail"
	@$(CC) $(WARN) $(EXPECT_FAIL) -DQPOOL_BAD_BACKWARD_PADDING -c $(QPOOL_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "Pool backward: padding must be smaller"
	@echo "[qpool] all pool checks behaved as expected"

# Accumulator checks of the attention layers (cpp/q*attention*.hpp).
#
# Clean, qattention_static_regressions.cpp must build at C++14 and C++17. Each
# QATTENTION_BAD=n build asks one sum of one layer for more than its accumulator
# holds, or a softmax for wider scores than its exp table covers, and must be
# refused with the message that names the layer and the limit.
QATT_REG     = qattention_static_regressions.cpp
QATT_REG_OUT = ./output/qattention_static_regressions
QATT_BAD     = \
                 "1|QAttention1D: AccumType cannot hold the projection sum" \
                 "2|QAttention1D: AccumType cannot hold the K^T V sum" \
                 "3|QAttention1D: AccumType cannot hold the Q' KV sum" \
                 "4|QAttention1D: AccumType cannot hold the K^T V sum" \
                 "5|QAttentionSoftmax1D: AccumType cannot hold the projection sum" \
                 "6|QAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "7|QAttentionSoftmax1D: AccumType cannot hold the A V sum" \
                 "8|QAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "9|QCausalAttention1D: AccumType cannot hold the projection sum" \
                 "10|QCausalAttention1D: AccumType cannot hold the Q' KV sum" \
                 "11|QCausalAttention1D: AccumType cannot hold the K^T V sum" \
                 "12|QCausalAttentionSoftmax1D: AccumType cannot hold the projection sum" \
                 "13|QCausalAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "14|QCausalAttentionSoftmax1D: AccumType cannot hold the A V sum" \
                 "15|QCausalAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "16|QCrossAttention1D: AccumType cannot hold the projection sum" \
                 "17|QCrossAttention1D: AccumType cannot hold the K^T V sum" \
                 "18|QCrossAttention1D: AccumType cannot hold the Q' KV sum" \
                 "19|QCrossAttention1D: AccumType cannot hold the K^T V sum" \
                 "20|QCrossAttentionSoftmax1D: AccumType cannot hold the projection sum" \
                 "21|QCrossAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "22|QCrossAttentionSoftmax1D: AccumType cannot hold the A V sum" \
                 "23|QCrossAttentionSoftmax1D: AccumType cannot hold the Q K^T sum" \
                 "24|QAttention1D: AccumType cannot hold the K^T V sum" \
                 "25|QAttentionSoftmax1D: the exp table takes 8-bit scores only" \
                 "26|QCausalAttentionSoftmax1D: the exp table takes 8-bit scores only" \
                 "27|QCrossAttentionSoftmax1D: the exp table takes 8-bit scores only" \
                 "28|QSoftmax1D: the exp table takes 8-bit inputs only"

.PHONY: qattention_static_regressions
qattention_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[qattention] clean build at -std=$$std"; \
		$(CC) -std=$$std $(WARN) -o $(QATT_REG_OUT) $(QATT_REG) $(INCLUDES) && $(QATT_REG_OUT) || exit 1; \
	done
	@for bad in $(QATT_BAD); do \
		echo "[qattention] must fail: $${bad#*|}"; \
		$(CC) $(WARN) $(EXPECT_FAIL) -DQATTENTION_BAD=$${bad%%|*} -c $(QATT_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -qF "$${bad#*|}" || { echo "[qattention] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[qattention] all accumulator checks behaved as expected"

# -----------------------------------------------------------------------------
# Compile-time limits on the number of products in the sums of the recurrent
# cells, the mixture-of-experts routers and QAnfis, and on the width of a Q
# format in the integer bridge.
# -----------------------------------------------------------------------------
# Clean, qsum_static_regressions.cpp must build at C++14 and C++17. Each
# QSUM_BAD=n build asks one sum for more than its accumulator holds, or a layer
# for a storage type it cannot run with, and must be refused with the message that
# names the layer.
QSUM_REG     = qsum_static_regressions.cpp
QSUM_REG_OUT = ./output/qsum_static_regressions
QSUM_BAD     = \
                 "1|QLSTMCell: an int32 sum" \
                 "2|QLSTMCell: an int32 sum" \
                 "3|QGRUCell: an int32 sum" \
                 "4|QGRUCell: an int32 sum" \
                 "5|QCfCCell: an int32 sum" \
                 "6|QCfCCell: an int32 sum" \
                 "7|QCfCCell: an int32 sum" \
                 "8|QLSTMSequence: an int32 sum" \
                 "9|QLSTMSequence: an int32 sum" \
                 "10|QMixtureOfExperts: AccumType cannot hold the router's sum" \
                 "11|QTopKMixtureOfExperts: AccumType cannot hold the router's sum" \
                 "12|QAnfis: AccumType cannot hold a consequent's sum" \
                 "13|QMixtureOfExperts: AccumType cannot hold the router's sum" \
                 "14|QAnfis: AccumType cannot hold a consequent's sum" \
                 "15|The integer bridge takes Q formats of up to 32 bits" \
                 "16|The integer bridge takes Q formats of up to 32 bits" \
                 "17|QArgMax: OutStorage cannot hold every index" \
                 "18|QArgMax: OutStorage cannot hold every index" \
                 "19|QLSTMCell: GateActStorage must be" \
                 "20|QLSTMCell: CellStorage must be" \
                 "21|QLSTMCell: CellStorage must be" \
                 "22|QGRUCell: GateActStorage must be" \
                 "23|QGRUCell: HiddenStorage must be" \
                 "24|QGRUCell: HiddenStorage must be" \
                 "25|QStateSpace1D: inputs must be 16 bits wide at most" \
                 "26|QSelectiveStateSpace1D: inputs must be 16 bits wide at most" \
                 "27|QMfcc: an int32 coefficient cannot hold the sum" \
                 "28|Adaptation takes at most 2^31 sampled output pixels" \
                 "29|Adaptation takes at most 2^31 sampled output pixels" \
                 "30|QDetectionPostProcess: the regular form takes at most 2^32 class scores" \
                 "31|QDetectionPostProcess: class indices are 32-bit" \
                 "32|QTemporalUncertainty: at most 65536 classes"

.PHONY: qsum_static_regressions
qsum_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[qsum] clean build at -std=$$std"; \
		$(CC) -std=$$std $(WARN) -o $(QSUM_REG_OUT) $(QSUM_REG) $(INCLUDES) && $(QSUM_REG_OUT) || exit 1; \
	done
	@for bad in $(QSUM_BAD); do \
		echo "[qsum] must fail: $${bad#*|}"; \
		$(CC) $(WARN) $(EXPECT_FAIL) -DQSUM_BAD=$${bad%%|*} -c $(QSUM_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -qF "$${bad#*|}" || { echo "[qsum] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[qsum] all limits behaved as expected"

# -----------------------------------------------------------------------------
# Compile-time class limit of the softmax in a DenseHead (cpp/densehead.hpp)
# and in a network with a classifier output layer.
# -----------------------------------------------------------------------------
# Clean, head_static_regressions.cpp must build at C++14 and C++17 and run. Each
# HEAD_BAD_* build trains a softmax head with one class more than its type can
# sum, or runs such a network, and must be refused with the layer's own message.
HEAD_REG      = head_static_regressions.cpp
HEAD_REG_OUT  = ./output/head_static_regressions
HEAD_REG_DEFS = -DTINYMIND_USE_EXP_8_8=1 -DTINYMIND_USE_EXP_16_16=1

.PHONY: head_static_regressions
head_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[head] clean build at -std=$$std"; \
		$(CC) -std=$$std $(WARN) $(HEAD_REG_DEFS) -o $(HEAD_REG_OUT) $(HEAD_REG) ../../cpp/lookupTables.cpp $(INCLUDES) && $(HEAD_REG_OUT) || exit 1; \
	done
	@for bad in TRAIN WIDE DELTAS; do \
		echo "[head] HEAD_BAD_$$bad must fail"; \
		$(CC) $(WARN) $(HEAD_REG_DEFS) $(EXPECT_FAIL) -DHEAD_BAD_$$bad -c $(HEAD_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "DenseHead: too many outputs for this loss" || exit 1; \
	done
	@echo "[head] HEAD_BAD_NETWORK must fail"
	@$(CC) $(WARN) $(HEAD_REG_DEFS) $(EXPECT_FAIL) -DHEAD_BAD_NETWORK -c $(HEAD_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -q "Too many outputs for the softmax in this ValueType"
	@echo "[head] the class limit behaved as expected"

# -----------------------------------------------------------------------------
# Q formats that cannot represent 1, or a larger whole number that a layer needs
# (cpp/constants.hpp).
# -----------------------------------------------------------------------------
# Clean, one_static_regressions.cpp must build at C++14 and C++17 and run. Each
# ONE_BAD=n build needs a number in a format that cannot hold it (a bias, a
# learning rate, an activation's derivative, a KAN's grid) and must be refused
# with its message.
ONE_REG     = one_static_regressions.cpp
ONE_REG_OUT = ./output/one_static_regressions
ONE_BAD     = \
           "1|This Q format cannot represent 1" \
           "2|This Q format cannot represent 1" \
           "3|This Q format cannot represent 1" \
           "4|This Q format cannot represent 1" \
           "5|This Q format cannot represent 1" \
           "6|This Q format cannot represent 1" \
           "7|This Q format cannot represent 1" \
           "8|This Q format cannot represent 1" \
           "9|This Q format cannot represent 1" \
           "10|This Q format cannot represent 1" \
           "11|This Q format cannot represent 1" \
           "12|This Q format cannot represent 1" \
           "13|This Q format cannot represent 1" \
           "14|This Q format cannot represent 1" \
           "15|This Q format cannot represent 1" \
           "16|This Q format cannot represent 1" \
           "17|Capped Relu: this Q format cannot represent the cap" \
           "18|Generalized bell: this Q format cannot represent 64" \
           "19|B-spline grid: this Q format cannot represent GridSize" \
           "20|KAN: this Q format cannot represent 2" \
           "21|Dual math: this Q format cannot represent 2" \
           "22|Gradient clipping: this Q format cannot represent the bound" \
           "23|Gradient clipping: this Q format cannot represent the bound" \
           "24|L2 weight decay: this Q format cannot represent lambda" \
           "25|Step decay: this Q format cannot represent the decay factor" \
           "26|Adam: this Q format cannot represent beta1, beta2 or epsilon" \
           "27|RMSprop: this Q format cannot represent the decay or epsilon" \
           "28|B-spline: this Q format cannot represent SplineDegree" \
           "29|FFT1D requires a signed Q format" \
           "30|A KAN updates its weights on every call to trainNetwork()" \
           "31|This Q format has no 1/4, the default learning rate" \
           "32|DefaultNetworkInitializer is for Q formats"

.PHONY: one_static_regressions
one_static_regressions:
	$(MKDIR)
	@for std in c++14 c++17; do \
		echo "[one] clean build at -std=$$std"; \
		$(CC) -std=$$std $(WARN) -o $(ONE_REG_OUT) $(ONE_REG) $(INCLUDES) && $(ONE_REG_OUT) || exit 1; \
	done
	@for bad in $(ONE_BAD); do \
		echo "[one] must fail: $${bad%%|*} $${bad#*|}"; \
		$(CC) $(WARN) $(EXPECT_FAIL) -DONE_BAD=$${bad%%|*} -c $(ONE_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -qF "$${bad#*|}" || { echo "[one] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[one] every format behaved as expected"

# -----------------------------------------------------------------------------
# Activations whose lookup table was not compiled in (cpp/tanh.hpp and the
# others). Without LUT_BAD the file builds; each LUT_BAD=n must be refused with
# a message that names the macro to define.
# -----------------------------------------------------------------------------
LUT_REG = lut_static_regressions.cpp
LUT_BAD = "1|TINYMIND_USE_TANH_8_8=1" "2|TINYMIND_USE_SIGMOID_8_8=1" "3|TINYMIND_USE_EXP_8_8=1" \
          "4|TINYMIND_USE_LOG_8_8=1" "5|TINYMIND_USE_SIN_8_8=1" "6|TINYMIND_USE_COS_8_8=1"

.PHONY: lut_static_regressions
lut_static_regressions:
	$(CC) -std=c++14 $(WARN) -c $(LUT_REG) -o /dev/null $(INCLUDES)
	@for bad in $(LUT_BAD); do \
		echo "[lut] must fail and name $${bad#*|}"; \
		$(CC) -std=c++14 $(WARN) $(EXPECT_FAIL) -DLUT_BAD=$${bad%%|*} -c $(LUT_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -E 'error:.*static' | grep -qF "$${bad#*|}" || { echo "[lut] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[lut] every missing table is named"

# -----------------------------------------------------------------------------
# Weights from an array (cpp/include/nnproperties.hpp). Without WEIGHTS_BAD the
# file builds; an array of the wrong length, of 64-bit unsigned integers, or of
# raw integers for a floating-point network must be refused.
# -----------------------------------------------------------------------------
WEIGHTS_REG = weights_static_regressions.cpp
WEIGHTS_BAD = "1|exactly one value for each weight" "2|exactly one value for each weight" \
              "3|Raw weights of 64 bits have to be signed" "4|takes its weights from an array of float or double"

.PHONY: weights_static_regressions
weights_static_regressions:
	$(CC) -std=c++14 $(WARN) -c $(WEIGHTS_REG) -o /dev/null $(INCLUDES)
	@for bad in $(WEIGHTS_BAD); do \
		echo "[weights] must fail: $${bad%%|*} $${bad#*|}"; \
		$(CC) -std=c++14 $(WARN) $(EXPECT_FAIL) -DWEIGHTS_BAD=$${bad%%|*} -c $(WEIGHTS_REG) -o /dev/null $(INCLUDES) 2>&1 | grep -E 'error:' | grep -qF "$${bad#*|}" || { echo "[weights] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[weights] every bad array was refused"

# -----------------------------------------------------------------------------
# Standalone layers without gradients (conv1d.hpp, conv2d.hpp, ...). Without
# LAYER_BAD the file builds; training a layer or a network that was declared with
# IsTrainable = false must be refused.
# -----------------------------------------------------------------------------
LAYER_REG = layer_static_regressions.cpp

.PHONY: layer_static_regressions
layer_static_regressions:
	$(CC) -std=c++14 $(WARN) -c $(LAYER_REG) -o /dev/null $(INCLUDES) -DTINYMIND_USE_SIGMOID_8_8=1
	@for bad in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19; do \
		echo "[layer] must fail: $$bad"; \
		$(CC) -std=c++14 $(WARN) $(EXPECT_FAIL) -DLAYER_BAD=$$bad -c $(LAYER_REG) -o /dev/null $(INCLUDES) -DTINYMIND_USE_SIGMOID_8_8=1 2>&1 | grep -E 'error:' | grep -qE "declared with IsTrainable = false(, so it has no gradients|: it has no (learning|momentum|acceleration) rate|: it has no deltas|: it cannot be trained)" || { echo "[layer] FAIL: bad build $$bad was not refused as expected"; exit 1; }; \
	done
	@echo "[layer] training was refused in every layer and network without gradients"

# -----------------------------------------------------------------------------
# Deep Q-learning on observations (cpp/deepqlearn.hpp). Without DQN_BAD the file
# builds; a network that cannot learn from single transitions, or a size of 0,
# must be refused.
# -----------------------------------------------------------------------------
DQN_REG = dqn_static_regressions.cpp
DQN_BAD = "1|needs IsTrainable = true" "2|a recurrent network cannot learn from" \
          "3|cannot have a softmax output" "4|at least two actions" \
          "5|must hold at least one transition" "6|after at least one training step"
DQN_DEFINES = -DTINYMIND_USE_EXP_16_16=1

.PHONY: dqn_static_regressions
dqn_static_regressions:
	$(CC) -std=c++14 $(WARN) -c $(DQN_REG) -o /dev/null $(INCLUDES) $(DQN_DEFINES)
	@for bad in $(DQN_BAD); do \
		echo "[dqn] must fail: $${bad%%|*} $${bad#*|}"; \
		$(CC) -std=c++14 $(WARN) $(EXPECT_FAIL) -DDQN_BAD=$${bad%%|*} -c $(DQN_REG) -o /dev/null $(INCLUDES) $(DQN_DEFINES) 2>&1 | grep -E 'error:.*static' | grep -qF "$${bad#*|}" || { echo "[dqn] FAIL: bad build $${bad%%|*} was not refused as expected"; exit 1; }; \
	done
	@echo "[dqn] every unsuitable network and size was refused"

# -----------------------------------------------------------------------------
# Settings that every source file of a program has to share (cpp/qaffine.hpp).
# Two files with the same settings link and run; with different ones the linker
# must report the setting by name.
# -----------------------------------------------------------------------------
SETTINGS_SRC = settings_mismatch.cpp
SETTINGS_OUT = ./output/settings_mismatch
SETTINGS     = -DTINYMIND_ENABLE_QUANTIZATION=1

.PHONY: settings_mismatch
settings_mismatch:
	$(MKDIR)
	@set -e; for set in "" "-DTINYMIND_SINGLE_ROUNDING=1" "-DTINYMIND_ENABLE_FLOAT=1"; do \
		$(CC) -std=c++14 $(WARN) $(SETTINGS) $$set -DSETTINGS_MAIN -c $(SETTINGS_SRC) -o $(SETTINGS_OUT)_main$$set.o $(INCLUDES); \
		$(CC) -std=c++14 $(WARN) $(SETTINGS) $$set -c $(SETTINGS_SRC) -o $(SETTINGS_OUT)_other$$set.o $(INCLUDES); \
		$(CC) $(SETTINGS_OUT)_main$$set.o $(SETTINGS_OUT)_other$$set.o -o $(SETTINGS_OUT); \
		$(SETTINGS_OUT); \
	done
	@for name in TINYMIND_SINGLE_ROUNDING TINYMIND_ENABLE_FLOAT; do \
		echo "[settings] must not link: $$name"; \
		if $(CC) $(SETTINGS_OUT)_main.o $(SETTINGS_OUT)_other-D$$name=1.o -o $(SETTINGS_OUT) >$(SETTINGS_OUT).log 2>&1; then echo "[settings] FAIL: files that disagree about $$name were linked"; exit 1; fi; \
		grep -qF "$${name}_differs_between_source_files" $(SETTINGS_OUT).log || { echo "[settings] FAIL: the linker did not name $$name"; cat $(SETTINGS_OUT).log; exit 1; }; \
	done
	@echo "[settings] files with different settings do not link"

# -----------------------------------------------------------------------------
# ARM cross-compilation (build-only). HARD gate.
#
# The matrix above builds every gate corner with the host g++ and freestanding
# -D macros -- it proves the headers stay free of hosted deps, but it never
# proves they *assemble for a Cortex-M*. Host x86 hides ABI/size assumptions,
# int-width edge cases, missing intrinsics and soft/hard-float behaviour. This
# target compiles (no link -- bare metal has no libc/startup here) the smoke
# source across representative Cortex-M profiles and float ABIs with the real
# arm-none-eabi toolchain. Compile-only catches the large majority of
# target-only breakage without any hardware.
ARM_CXX  ?= arm-none-eabi-g++
ARM_STD  ?= -std=c++17
ARM_WARN ?= -Wall -Wextra -Werror -Wpedantic
ARM_M0   = -mcpu=cortex-m0plus -mfloat-abi=soft -mthumb
ARM_M4   = -mcpu=cortex-m4 -mfloat-abi=hard -mfpu=fpv4-sp-d16 -mthumb
ARM_M33  = -mcpu=cortex-m33 -mfloat-abi=hard -mfpu=fpv5-sp-d16 -mthumb

.PHONY: arm_crosscompile
arm_crosscompile:
	@command -v $(ARM_CXX) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CXX) not found. sudo apt install gcc-arm-none-eabi"; exit 1; }
	@echo "[arm] cortex-m0plus soft-float: freestanding"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M0) -c $(SOURCES) $(INCLUDES) -o /dev/null
	@echo "[arm] cortex-m0plus soft-float: quant freestanding (deployable int8 shape)"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M0) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm] cortex-m0plus soft-float: quant freestanding at -std=c++14 (the language floor)"
	$(ARM_CXX) -std=c++14 $(ARM_WARN) $(ARM_M0) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm] cortex-m4 hard-float: float forward-pass (no stdlib)"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M4) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -o /dev/null
	@echo "[arm] cortex-m4 hard-float: quant freestanding"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M4) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm] cortex-m4 hard-float: fp16 storage tier"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M4) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_FP16=1 -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm] cortex-m33 hard-float: freestanding"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M33) -c $(SOURCES) $(INCLUDES) -o /dev/null
	@echo "[arm] cortex-m33 hard-float: quant freestanding"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M33) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm] cortex-m4 hard-float: quant + SIMD_ARM_DSP (SMLAD backend)"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M4) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 -o /dev/null
	@echo "[arm] cortex-m33 hard-float: quant + SIMD_ARM_DSP (SMLAD backend)"
	$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M33) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 -o /dev/null
	@echo "[arm] cortex-m0plus: SIMD_ARM_DSP must be refused (no DSP extension)"
	@$(ARM_CXX) $(ARM_STD) $(ARM_WARN) $(ARM_M0) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 -o /dev/null 2>&1 | grep -q "requires a core with the Arm DSP extension"
	@echo "arm_crosscompile: all Cortex-M corners assemble clean"

# Same Cortex-M corners, cross-compiled with Clang instead of GCC.
#
# arm_crosscompile proves the headers assemble for a Cortex-M with
# arm-none-eabi-g++. Clang is now a first-class host toolchain here, and the
# LLVM embedded toolchain for Arm is a real deployment path, so the target
# profile deserves the same second-compiler treatment the host already gets.
# Every finding from adding Clang so far has been at an edge rather than in the
# core, and the cross-compile edge was the last one left uncovered.
#
# Clang is a cross-compiler by construction -- one binary, every target -- so
# this needs no separate toolchain install. What it does need is a C++ library
# for the target, and it borrows the arm-none-eabi GCC one already required by
# arm_crosscompile: ARM_CLANG_INC asks that GCC for its own include search path
# and feeds it back as -isystem. Querying the installed compiler rather than
# hardcoding paths keeps this working across toolchain versions, where the
# 13.2.1 in the path would otherwise rot. Only the library dirs are borrowed:
# GCC's own include/ and include-fixed/ hold compiler builtin headers
# (arm_acle.h, arm_mve.h, stdint-gcc.h) written against GCC's builtins, and
# placed ahead of Clang's resource dir they shadow Clang's versions -- GCC's
# arm_acle.h does not even parse under Clang.
#
# -fno-exceptions -fno-rtti matches how this code is actually deployed and
# avoids depending on target unwind tables that bare-metal Clang does not
# supply by default. Compile-only, like the GCC target: no link, no startup.
ARM_CLANG      ?= clang++
ARM_GCC_SEARCH  = $(shell $(ARM_CXX) -E -x c++ - -v </dev/null 2>&1 | \
                    sed -n '/\#include <...>/,/End of search/p' | \
                    grep '^ /' | tr '\n' ' ')
ARM_GCC_PRIVATE = $(shell $(ARM_CXX) -print-file-name=include) \
                  $(shell $(ARM_CXX) -print-file-name=include-fixed)
ARM_CLANG_INC   = $(patsubst %,-isystem %,$(filter-out $(ARM_GCC_PRIVATE),$(ARM_GCC_SEARCH)))
ARM_CLANG_BASE  = --target=arm-none-eabi $(ARM_STD) $(ARM_WARN) \
                  -ffreestanding -fno-exceptions -fno-rtti

.PHONY: arm_crosscompile_clang
arm_crosscompile_clang:
	@command -v $(ARM_CLANG) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CLANG) not found. sudo apt install clang"; exit 1; }
	@command -v $(ARM_CXX) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CXX) not found -- its target C++ headers are required. sudo apt install gcc-arm-none-eabi"; exit 1; }
	@echo "[arm-clang] cortex-m0plus soft-float: freestanding"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M0) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -o /dev/null
	@echo "[arm-clang] cortex-m0plus soft-float: quant freestanding (deployable int8 shape)"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M0) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm-clang] cortex-m4 hard-float: float forward-pass (no stdlib)"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M4) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -o /dev/null
	@echo "[arm-clang] cortex-m4 hard-float: quant freestanding"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M4) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm-clang] cortex-m4 hard-float: fp16 storage tier"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M4) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_FP16=1 -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm-clang] cortex-m33 hard-float: freestanding"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M33) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -o /dev/null
	@echo "[arm-clang] cortex-m33 hard-float: quant freestanding"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M33) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o /dev/null
	@echo "[arm-clang] cortex-m4 hard-float: quant + SIMD_ARM_DSP (SMLAD backend)"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M4) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 -o /dev/null
	@echo "[arm-clang] cortex-m33 hard-float: quant + SIMD_ARM_DSP (SMLAD backend)"
	$(ARM_CLANG) $(ARM_CLANG_BASE) $(ARM_M33) $(ARM_CLANG_INC) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1 -o /dev/null
	@echo "arm_crosscompile_clang: all Cortex-M corners assemble clean with $(ARM_CLANG)"

# -----------------------------------------------------------------------------
# SMLAD backend executed on an emulated Cortex-M4. HARD gate.
#
# TINYMIND_ENABLE_SIMD_ARM_DSP is the one SIMD backend no CI host can run: its
# instructions (SMLAD / SXTB16 / SSUB16) are AArch32-only, so the hosted
# suites never touch it and arm_crosscompile only proves it assembles. This
# links qemu_m/simd_qemu_test.cpp into a bare-metal image for QEMU's
# mps2-an386 machine (a Cortex-M4) and runs it under semihosting. The test
# sweeps every length 0..80, every x/w byte misalignment and the int8
# extremes against the scalar reference, for the dot product and the 2x2
# kernel, then checks the out-of-line convolution kernel, QPointwiseConv2D,
# padded QConv2DPerChannel and QDense end to end; QEMU's exit status is the
# test's.
#
# Three images, because the kernel has three code shapes: GCC (inline-asm
# SXTB16 ROR #8, unaligned LDR), Clang with -munaligned-access (folded rotate,
# LDR) and Clang at its bare-metal default (strict alignment, so every word
# load splits into LDRBs). Each image must also contain an SMLAD -- a build
# that silently fell back to scalar would otherwise pass while testing
# nothing. QEMU is functionally exact, not cycle-accurate: this proves
# bit-exactness, never speed; speed is measured on hardware.
#
# Two more images build the test translation unit with UndefinedBehavior-
# Sanitizer in trap mode (-fsanitize-trap=undefined). Trap mode needs no
# runtime, so it works bare-metal: a failed check executes UDF, the core
# faults, and Fault_Handler exits through semihosting with a failure. This is
# the only UB check the SMLAD path gets -- the hosted sanitizer jobs cannot
# run it. The startup file stays uninstrumented: its linker-symbol pointer
# walk is not the code under test and trips the pointer checks. GCC and Clang
# both, because they catch different things: a planted signed overflow whose
# result is discarded is caught by Clang only (GCC rewrites the multiply
# before instrumenting it), one whose result is used is caught by both.
QEMU_ARM        ?= qemu-system-arm
ARM_OBJDUMP     ?= arm-none-eabi-objdump
ARM_DSP_DIR      = qemu_m
ARM_DSP_SRC      = $(ARM_DSP_DIR)/simd_qemu_test.cpp $(ARM_DSP_DIR)/startup_mps.cpp
ARM_DSP_DEFS     = -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_ARM_DSP=1
ARM_DSP_CFLAGS   = $(ARM_STD) $(ARM_WARN) -O2 -ffreestanding -fno-exceptions -fno-rtti \
                   $(INCLUDES) -I$(ARM_DSP_DIR) $(ARM_DSP_DEFS)
ARM_DSP_LDFLAGS  = $(ARM_M4) -nostdlib -T $(ARM_DSP_DIR)/mps2_an386.ld -Wl,-z,noexecstack -lgcc
ARM_DSP_UBSAN    = -fsanitize=undefined -fsanitize-trap=undefined
QEMU_ARM_FLAGS   = -M mps2-an386 -nographic -monitor none -serial none \
                   -semihosting-config enable=on,target=native

.PHONY: arm_dsp_qemu
arm_dsp_qemu:
	@command -v $(ARM_CXX) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CXX) not found. sudo apt install gcc-arm-none-eabi"; exit 1; }
	@command -v $(ARM_CLANG) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CLANG) not found. sudo apt install clang"; exit 1; }
	@command -v $(QEMU_ARM) >/dev/null 2>&1 || { echo "ERROR: $(QEMU_ARM) not found. sudo apt install qemu-system-arm"; exit 1; }
	$(MKDIR)
	$(ARM_CXX) $(ARM_DSP_CFLAGS) $(ARM_M4) $(ARM_DSP_SRC) $(ARM_DSP_LDFLAGS) -o ./output/arm_dsp_gcc.elf
	@for mode in unaligned strict; do \
	  align=$$( [ $$mode = unaligned ] && echo -munaligned-access ); \
	  for src in simd_qemu_test startup_mps; do \
	    $(ARM_CLANG) --target=arm-none-eabi $(ARM_M4) $(ARM_CLANG_INC) $(ARM_DSP_CFLAGS) $$align \
	      -c $(ARM_DSP_DIR)/$$src.cpp -o ./output/arm_dsp_clang_$${mode}_$$src.o || exit 1; \
	  done; \
	  $(ARM_CXX) ./output/arm_dsp_clang_$${mode}_simd_qemu_test.o ./output/arm_dsp_clang_$${mode}_startup_mps.o $(ARM_DSP_LDFLAGS) -o ./output/arm_dsp_clang_$$mode.elf || exit 1; \
	done
	$(ARM_CXX) $(ARM_DSP_CFLAGS) $(ARM_M4) $(ARM_DSP_UBSAN) -c $(ARM_DSP_DIR)/simd_qemu_test.cpp -o ./output/arm_dsp_gcc_ubsan_test.o
	$(ARM_CXX) $(ARM_DSP_CFLAGS) $(ARM_M4) -c $(ARM_DSP_DIR)/startup_mps.cpp -o ./output/arm_dsp_gcc_ubsan_startup.o
	$(ARM_CXX) ./output/arm_dsp_gcc_ubsan_test.o ./output/arm_dsp_gcc_ubsan_startup.o $(ARM_DSP_LDFLAGS) -o ./output/arm_dsp_gcc_ubsan.elf
	$(ARM_CLANG) --target=arm-none-eabi $(ARM_M4) $(ARM_CLANG_INC) $(ARM_DSP_CFLAGS) -munaligned-access $(ARM_DSP_UBSAN) \
	  -c $(ARM_DSP_DIR)/simd_qemu_test.cpp -o ./output/arm_dsp_clang_ubsan_test.o
	$(ARM_CLANG) --target=arm-none-eabi $(ARM_M4) $(ARM_CLANG_INC) $(ARM_DSP_CFLAGS) -munaligned-access \
	  -c $(ARM_DSP_DIR)/startup_mps.cpp -o ./output/arm_dsp_clang_ubsan_startup.o
	$(ARM_CXX) ./output/arm_dsp_clang_ubsan_test.o ./output/arm_dsp_clang_ubsan_startup.o $(ARM_DSP_LDFLAGS) -o ./output/arm_dsp_clang_ubsan.elf
	@for img in gcc clang_unaligned clang_strict gcc_ubsan clang_ubsan; do \
	  elf=./output/arm_dsp_$$img.elf; \
	  $(ARM_OBJDUMP) -d $$elf | grep -q -w smlad || { echo "ARM_DSP GATE FAIL ($$img): no SMLAD in image -- backend not compiled in"; exit 1; }; \
	  echo "[qemu mps2-an386] $$img"; \
	  timeout 120 $(QEMU_ARM) $(QEMU_ARM_FLAGS) -kernel $$elf || { echo "ARM_DSP GATE FAIL ($$img)"; exit 1; }; \
	done
	@echo "arm_dsp_qemu: SMLAD backend bit-exact with scalar on emulated Cortex-M4 (gcc, clang, clang strict-align), no UB under gcc/clang UBSan"

# -----------------------------------------------------------------------------
# Helium (MVE) backends executed on an emulated Cortex-M55. HARD gate.
#
# TINYMIND_ENABLE_SIMD_HELIUM_MVE_I / _MVE_F are Armv8.1-M only, so like the
# SMLAD path no CI host can run them. The same test translation unit as
# arm_dsp_qemu is built with both Helium gates on and run on QEMU's
# mps3-an547 (Cortex-M55) under semihosting: the int8 dot product (dispatched
# to helium_mve_i) gets the per-lane sweep over one 16-lane vector, the
# length/misalignment sweep and the end-to-end layers; the fp32 dot product
# (helium_mve_f, which nothing dispatches to) is called directly and checked
# bit-exactly against a model of its lane arithmetic. The startup code turns
# on coprocessors 10/11 first, without which the first MVE instruction faults.
#
# GCC and Clang images, plus a UBSan trap-mode image from each (see
# arm_dsp_qemu). Each image must contain VMLADAVA (which objdump prints as its
# alias VMLAVA) and a vector VFMA, so a silent scalar fallback fails; objdump
# needs -m armv8.1-m.main or it leaves MVE undecoded. The MVE loads here are
# byte and word element loads with no alignment requirement beyond the
# element, so there is no strict-alignment variant.
ARM_M55          = -mcpu=cortex-m55 -mfloat-abi=hard -mthumb
HELIUM_DEFS      = -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_SIMD_HELIUM_MVE_I=1 \
                   -DTINYMIND_ENABLE_SIMD_HELIUM_MVE_F=1
HELIUM_CFLAGS    = $(ARM_STD) $(ARM_WARN) -O2 -ffreestanding -fno-exceptions -fno-rtti \
                   $(INCLUDES) -I$(ARM_DSP_DIR) $(HELIUM_DEFS)
HELIUM_LDFLAGS   = $(ARM_M55) -nostdlib -T $(ARM_DSP_DIR)/mps3_an547.ld -Wl,-z,noexecstack -lgcc
QEMU_M55_FLAGS   = -M mps3-an547 -nographic -monitor none -serial none \
                   -semihosting-config enable=on,target=native
HELIUM_IMAGES    = gcc gcc_ubsan clang clang_ubsan
# The images are independent, so they are built and run side by side; each
# image's output is printed in one piece when it ends. Every image runs even if
# another fails.
PAR_JOBS        ?= 4

.PHONY: helium_qemu
helium_qemu:
	@command -v $(ARM_CXX) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CXX) not found. sudo apt install gcc-arm-none-eabi"; exit 1; }
	@command -v $(ARM_CLANG) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CLANG) not found. sudo apt install clang"; exit 1; }
	@command -v $(QEMU_ARM) >/dev/null 2>&1 || { echo "ERROR: $(QEMU_ARM) not found. sudo apt install qemu-system-arm"; exit 1; }
	$(MKDIR)
	@$(MAKE) --no-print-directory -k -j$(PAR_JOBS) -Orecurse $(addprefix helium_image/,$(HELIUM_IMAGES))
	@echo "helium_qemu: MVE-I bit-exact and MVE-F matching its lane model on emulated Cortex-M55 (gcc, clang), no UB under gcc/clang UBSan"

.PHONY: $(addprefix helium_image/,$(HELIUM_IMAGES))
$(addprefix helium_image/,$(HELIUM_IMAGES)): helium_image/%:
	@echo "[build] helium_$*"
	@san="$(if $(filter %_ubsan,$*),$(ARM_DSP_UBSAN))"; \
	case $* in \
	  gcc*)   cxx="$(ARM_CXX) $(HELIUM_CFLAGS) $(ARM_M55)";; \
	  clang*) cxx="$(ARM_CLANG) --target=arm-none-eabi $(ARM_M55) $(ARM_CLANG_INC) $(HELIUM_CFLAGS)";; \
	esac; \
	$$cxx $$san -c $(ARM_DSP_DIR)/simd_qemu_test.cpp -o ./output/helium_$*_test.o || exit 1; \
	$$cxx -c $(ARM_DSP_DIR)/startup_mps.cpp -o ./output/helium_$*_startup.o || exit 1; \
	$(ARM_CXX) ./output/helium_$*_test.o ./output/helium_$*_startup.o $(HELIUM_LDFLAGS) \
	  -o ./output/helium_$*.elf || exit 1
	@$(ARM_OBJDUMP) -d -m armv8.1-m.main ./output/helium_$*.elf > ./output/helium_$*.dis
	@grep -q -E '[[:space:]]vmlava\.s8[[:space:]]' ./output/helium_$*.dis || \
	  { echo "HELIUM GATE FAIL ($*): no VMLADAVA in image -- MVE-I backend not compiled in"; exit 1; }
	@grep -q -E '[[:space:]]vfma\.f32[[:space:]]+q' ./output/helium_$*.dis || \
	  { echo "HELIUM GATE FAIL ($*): no vector VFMA in image -- MVE-F backend not compiled in"; exit 1; }
	@echo "[qemu mps3-an547] $*"
	@timeout 1200 $(QEMU_ARM) $(QEMU_M55_FLAGS) -kernel ./output/helium_$*.elf || { echo "HELIUM GATE FAIL ($*)"; exit 1; }

# -----------------------------------------------------------------------------
# Heap-free guarantee (build-only). HARD gate.
#
# tinymind targets no-heap MCUs: the library must never pull in the dynamic
# allocator. This compiles the freestanding + quant corners to objects and
# asserts none references malloc / operator new (Itanium ABI: _Znwj/_Znwm =
# new, _Znaj/_Znam = new[], _Zdl*/_Zda* = delete). A regression that adds a
# std::vector / new into an embedded header re-triggers the gate.
.PHONY: heapfree
heapfree:
	$(MKDIR)
	$(CC) $(ARM_STD) $(WARN) -c $(SOURCES) $(INCLUDES) -o ./output/heapfree_free.o
	$(CC) $(ARM_STD) $(WARN) -c $(SOURCES) $(INCLUDES) -DTINYMIND_ENABLE_QUANTIZATION=1 -o ./output/heapfree_quant.o
	@fail=0; for o in free quant; do \
	  syms="$$(nm -u ./output/heapfree_$$o.o | grep -iE '(^| )(malloc|calloc|realloc|free|_Zn[aw][jm]|_Zd[al][apv]|__cxa_guard)' || true)"; \
	  if [ -n "$$syms" ]; then echo "HEAP GATE FAIL ($$o corner): dynamic-allocation or static-guard symbols referenced:"; echo "$$syms"; fail=1; fi; \
	done; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "heapfree: no dynamic-allocation or static-guard symbols in freestanding or quant object"

# -----------------------------------------------------------------------------
# Static stack-usage report (build-only). ADVISORY.
#
# Embedded parts have kilobytes of RAM; unbounded per-frame stack is a class of
# bug the runtime bench::stackHighWater watermark only catches after the fact.
# -fstack-usage emits a .su file with the worst-case frame of every function.
# This reports the deepest frames for the deployable Cortex-M4 int8 shape so a
# reviewer can eyeball growth. Advisory: template frames vary by compiler and
# the aggregating harness function dominates, so this informs, never blocks.
.PHONY: stack_usage
stack_usage:
	$(MKDIR)
	@command -v $(ARM_CXX) >/dev/null 2>&1 || { echo "ERROR: $(ARM_CXX) not found. sudo apt install gcc-arm-none-eabi"; exit 1; }
	$(ARM_CXX) $(ARM_STD) $(WARN) $(ARM_M4) -Os -c $(SOURCES) $(INCLUDES) \
		-DTINYMIND_ENABLE_QUANTIZATION=1 -fstack-usage -o ./output/stack_usage.o
	@su=$$(find . -name 'embedded_smoke_test.su' -o -name 'stack_usage.su' | head -1); \
	echo "=== deepest stack frames (Cortex-M4 int8, -Os), bytes ==="; \
	sort -t"	" -k2 -rn "$$su" | awk -F"	" 'NR<=12{printf "%8s  %s\n", $$2, $$1}'; \
	echo "stack_usage: advisory report (not a gate); full data in $$su"

run:
	$(OUT_FREESTANDING)
	$(OUT_NO_STDLIB)
	$(OUT_NO_FPU)
	$(OUT_HOSTED)
	$(OUT_QUANT_FREESTANDING)
	$(OUT_FP16_FREESTANDING)
	$(OUT_INT16_ACCUM_FREESTANDING)
	$(OUT_SIMD_DISABLED)

clean:
	rm -f ./output/*
