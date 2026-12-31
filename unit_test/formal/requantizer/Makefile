# Formal proofs (CBMC) for the int8 requantizer in cpp/qaffine.hpp: free of
# undefined behaviour, and equal to gemmlowp's two-step definition computed
# exactly, over every input of its contract. See README.md.
#
#   make -j16       every proof, then confirm every planted defect is caught
#   make prove      proofs only
#   make mutants    planted defects only (each must be reported)
#   make quick      a few fast jobs of each kind, about a minute (CI): a header
#                   that CBMC no longer reads fails here
#
# Every target covers both rounding kinds of qaffine.hpp. A job whose name
# starts with single_ is built with TINYMIND_SINGLE_ROUNDING=1.
#
# Needs cbmc and Bitwuzla on PATH (see ../arm_dsp_dot/README.md):
#   PATH=$PWD/../arm_dsp_dot/tools:$PWD/../arm_dsp_dot/.venv/bin:$PATH make -j16

CBMC   ?= cbmc
SOLVER ?= --bitwuzla
ROOT   := ../../../cpp
OUT    := output

CHECKS := --signed-overflow-check --undefined-shift-check
DEPS   := harness.cpp select_props.sh $(ROOT)/qaffine.hpp $(ROOT)/qadd.hpp $(ROOT)/include/tinymind_platform.hpp

# Every shift quantizeMultiplier() returns, -31 .. 31, and some past each end.
# One job per shift value: with the shift a constant the solver faces only the
# multiply.
SHIFTS := -1000 -40 -33 -32 $(shell seq -31 31) 32 33 40 1000
APPLY_TYPES := int8_t uint8_t int16_t int32_t
# QAdd's FastAddInput takes shifts 0..31.
ADDIN_SHIFTS := $(shell seq 0 31)

# Bitwuzla does not finish these in one piece (it was stopped after more than
# three hours), although the jobs next to them take under a minute. Each
# runs once per case of the harness's splitCase(); the cases job proves that
# every input falls into one of the CASES that are run.
SPLIT := apply_uint8_t_32
CASES := 19
CASE_NUMBERS := $(shell seq 0 $$(($(CASES) - 1)))

# SingleRounding differs from DoubleRounding for a right shift only; without
# one, both run the same function, and a few shifts show that they reach it.
SINGLE_SHIFTS := -1000 -32 -31 -5 -1 0 $(shell seq 1 31) 32 33 1000

PROOFS := kernels lshift cases \
          $(foreach t,$(APPLY_TYPES),$(foreach s,$(SHIFTS),apply_$(t)_$(s))) \
          $(foreach s,$(SHIFTS),mbqm_$(s)) \
          $(foreach s,$(ADDIN_SHIFTS),addin_$(s)) \
          $(foreach t,$(APPLY_TYPES),$(foreach s,$(SINGLE_SHIFTS),single_apply_$(t)_$(s))) \
          $(foreach s,$(SINGLE_SHIFTS),single_mbqm_$(s)) \
          $(foreach s,$(ADDIN_SHIFTS),single_addin_$(s))
QUICK  := lshift cases apply_int8_t_7 mbqm_7 addin_3 single_apply_int8_t_7 single_mbqm_7 single_addin_3

# Planted defects, each run at one point where it must be reported:
#   name := sed expression ; property ; dst type ; shift
# The sed applies to qaffine.hpp unless MUT_<name>_FILE names another header.
MUTANTS := threshold nudge rail int32_zp left_limit addin_nudge addin_negative \
           single_half single_twice single_addin
MUT_threshold  := s,(mask >> 1) + ((x < 0) ? 1 : 0),(mask >> 1),
MUT_threshold_ARGS := APPLY int8_t 31
MUT_nudge      := s,| static_cast<uint32_t>(0x40000000u);,| static_cast<uint32_t>(0x20000000u);,
MUT_nudge_ARGS := APPLY int8_t 7
# A rail inside int16 range lets the clamped value land inside [qmin, qmax];
# for int8 a 2^14 rail would still be outside, so it is checked at int16.
MUT_rail       := s,const int32_t rail = static_cast<int32_t>(1) << 30;,const int32_t rail = static_cast<int32_t>(1) << 14;,
MUT_rail_ARGS  := APPLY int16_t -3
# The 32-bit-storage fix undone: the zero point is added in int32 again.
MUT_int32_zp   := s,if (sizeof(DstStorageType) >= sizeof(int32_t)),if (false),
MUT_int32_zp_ARGS := APPLY int32_t 7
MUT_left_limit := s,const int32_t limit = INT32_MAX >> left_shift;,const int32_t limit = INT32_MAX >> (left_shift - 1);,
MUT_left_limit_ARGS := MBQM int8_t -5
# QAdd's fast input rescaling: the low word of the rounding nudge one short of
# 2^31, and the [x < 0] term applied at shift 0, where there is no second
# rounding to correct.
MUT_addin_nudge := s,static_cast<uint32_t>(0x80000000u);,static_cast<uint32_t>(0x7FFFFFFFu);,
MUT_addin_nudge_FILE := qadd.hpp
MUT_addin_nudge_ARGS := ADDIN int8_t 3
MUT_addin_negative := s,(static_cast<uint32_t>(x2) >> 31) \& negativeStep;,(static_cast<uint32_t>(x2) >> 31);,
MUT_addin_negative_FILE := qadd.hpp
MUT_addin_negative_ARGS := ADDIN int8_t 0
# SingleRounding: the low half of its rounding term lost (all of it at shift 1),
# the one-rounding path taking DoubleRounding's kernel, and the same low word
# lost in FastAddInput at shift 0.
MUT_single_half := s,| (half << 31);,| 0u;,
MUT_single_half_ARGS := APPLY int8_t 1
MUT_single_twice := s,? detail::multiplyRoundOnceInRange(,? detail::roundingHighMulDivideByPOTInRange(,
MUT_single_twice_ARGS := APPLY int8_t 7
MUT_single_addin := s,| ((negativeStep ^ 1u) << 31);,| 0u;,
MUT_single_addin_FILE := qadd.hpp
MUT_single_addin_ARGS := ADDIN int8_t 0

.PHONY: all prove mutants quick ci clean
all: prove mutants

prove: $(addprefix $(OUT)/,$(addsuffix .proved,$(PROOFS)))
	@echo "All $(words $(PROOFS)) requantizer proofs hold."

mutants: $(addprefix $(OUT)/mutant-,$(addsuffix .killed,$(MUTANTS)))
	@echo "All $(words $(MUTANTS)) planted defects were caught."

quick: $(addprefix $(OUT)/,$(addsuffix .proved,$(QUICK))) $(addprefix $(OUT)/mutant-,nudge.killed single_twice.killed)
	@echo "The quick requantizer proofs hold, and their planted defects were caught."

# quick with the pinned Bitwuzla (../requirements.txt), built if it is missing.
ci:
	$(MAKE) -C ../arm_dsp_dot .venv/.installed
	PATH="$(abspath ../arm_dsp_dot/tools):$(abspath ../arm_dsp_dot/.venv/bin):$$PATH" $(MAKE) quick

$(OUT):
	@mkdir -p $@

# The rounding kind of a job or mutant, from its name.
kind = -D TINYMIND_SINGLE_ROUNDING=$(if $(filter single_%,$(1)),1,0)

# $(1) include root, $(2) property, $(3) dst type, $(4) shift, $(5) case ('' for none),
# $(6) job name
cbmc_cmd = $(CBMC) harness.cpp --cpp11 -I $(1) $(call kind,$(6)) -D TM_PROP_$(2) -D TM_DST=$(3) \
           $(if $(4),-D TM_SHIFT=$(4)) $(if $(5),-D TM_CASE=$(5)) $(CHECKS)

# A missing function body is a silent unsoundness in CBMC: the call is skipped
# and its outputs become unconstrained. Fail on it rather than trust the run.
define run_proof
	@props=$$(./select_props.sh $(call cbmc_cmd,$(ROOT),$(2),$(3),$(4),$(5),$(1))); \
	test -n "$$props" || { echo "FAIL   $(1) (no properties selected)"; exit 1; }; \
	$(call cbmc_cmd,$(ROOT),$(2),$(3),$(4),$(5),$(1)) $$props $(SOLVER) > $(OUT)/$(1).log 2>&1; rc=$$?; \
	if grep -q "no body for function" $(OUT)/$(1).log; then \
	    echo "FAIL   $(1) (missing function model, see $(OUT)/$(1).log)"; exit 1; fi; \
	if [ $$rc -ne 0 ] || ! grep -q "^VERIFICATION SUCCESSFUL" $(OUT)/$(1).log; then \
	    echo "FAIL   $(1) (see $(OUT)/$(1).log)"; exit 1; fi; \
	echo "PROVED $(1)"; touch $(OUT)/$(1).proved
endef

# The once-only lemmas: every check, no property selection.
$(OUT)/kernels.proved $(OUT)/lshift.proved $(OUT)/cases.proved: $(OUT)/%.proved: $(DEPS) | $(OUT)
	@prop=$$(echo $* | tr a-z A-Z); \
	$(CBMC) harness.cpp --cpp11 -I $(ROOT) -D TM_PROP_$$prop -D TM_CASES=$(CASES) $(CHECKS) $(SOLVER) > $(OUT)/$*.log 2>&1; rc=$$?; \
	if grep -q "no body for function" $(OUT)/$*.log; then \
	    echo "FAIL   $* (missing function model)"; exit 1; fi; \
	if [ $$rc -ne 0 ] || ! grep -q "^VERIFICATION SUCCESSFUL" $(OUT)/$*.log; then \
	    echo "FAIL   $* (see $(OUT)/$*.log)"; exit 1; fi; \
	echo "PROVED $*"; touch $@

# CASES is set here, so a change to this file has to prove the lemma again.
$(OUT)/cases.proved: Makefile

# apply_<type>_<shift>: the type name contains an underscore, so split on the
# last one.
$(OUT)/apply_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,apply_$*,APPLY,$(shell echo $* | sed 's/_[^_]*$$//'),$(shell echo $* | sed 's/.*_//'))

$(OUT)/single_apply_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,single_apply_$*,APPLY,$(shell echo $* | sed 's/_[^_]*$$//'),$(shell echo $* | sed 's/.*_//'))

$(OUT)/single_mbqm_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,single_mbqm_$*,MBQM,int8_t,$*)

$(OUT)/single_addin_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,single_addin_$*,ADDIN,int8_t,$*)

# A split job: case_<n>_apply_<type>_<shift> for every case, and the job itself
# once they and the cases lemma are proved.
define split_rules
$(OUT)/case_%_$(1).proved: $(DEPS) | $(OUT)
	$$(call run_proof,case_$$*_$(1),APPLY,$(shell echo $(1) | sed 's/^apply_//; s/_[^_]*$$//'),$(shell echo $(1) | sed 's/.*_//'),$$*)

$(OUT)/$(1).proved: $(OUT)/cases.proved $(foreach c,$(CASE_NUMBERS),$(OUT)/case_$(c)_$(1).proved)
	@echo "PROVED $(1) ($(CASES) cases)"; touch $$@
endef
$(foreach j,$(SPLIT),$(eval $(call split_rules,$(j))))

$(OUT)/mbqm_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,mbqm_$*,MBQM,int8_t,$*)

$(OUT)/addin_%.proved: $(DEPS) | $(OUT)
	$(call run_proof,addin_$*,ADDIN,int8_t,$*)

# A mutant is caught when CBMC reports any failed property: a wrong result
# (the equivalence assertion) or undefined behaviour. A run that ends in
# neither verdict (a front-end error, a crash) is a failure of the check
# itself, never a catch and never a survivor.
$(OUT)/mutant-%.killed: $(DEPS) | $(OUT)
	@rm -rf $(OUT)/mutant-$*; mkdir -p $(OUT)/mutant-$*; \
	cp -r $(ROOT)/qaffine.hpp $(ROOT)/qadd.hpp $(ROOT)/include $(OUT)/mutant-$*/; \
	sed -i '$(MUT_$*)' $(OUT)/mutant-$*/$(or $(MUT_$*_FILE),qaffine.hpp); \
	if cmp -s $(ROOT)/$(or $(MUT_$*_FILE),qaffine.hpp) $(OUT)/mutant-$*/$(or $(MUT_$*_FILE),qaffine.hpp); then \
	    echo "FAIL   mutant $* (sed did not change the header)"; exit 1; fi; \
	set -- $(MUT_$*_ARGS); \
	props=$$(./select_props.sh $(CBMC) harness.cpp --cpp11 -I $(OUT)/mutant-$* $(call kind,$*) -D TM_PROP_$$1 -D TM_DST=$$2 \
	    -D TM_SHIFT=$$3 $(CHECKS)); \
	$(CBMC) harness.cpp --cpp11 -I $(OUT)/mutant-$* $(call kind,$*) -D TM_PROP_$$1 -D TM_DST=$$2 -D TM_SHIFT=$$3 $(CHECKS) \
	    $$props $(SOLVER) > $(OUT)/mutant-$*.log 2>&1; \
	if grep -q "^VERIFICATION FAILED" $(OUT)/mutant-$*.log; then \
	    echo "CAUGHT mutant $* ($$(grep -m1 ': FAILURE' $(OUT)/mutant-$*.log | sed 's/^ *//'))"; touch $@; \
	elif grep -q "^VERIFICATION SUCCESSFUL" $(OUT)/mutant-$*.log; then \
	    echo "FAIL   mutant $* survived (see $(OUT)/mutant-$*.log)"; exit 1; \
	else \
	    echo "FAIL   mutant $*: CBMC reached no verdict (see $(OUT)/mutant-$*.log)"; exit 1; fi

clean:
	rm -rf $(OUT)
