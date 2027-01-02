/**
* Copyright (c) 2026 Dan McLeran
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

#pragma once

/*
 * Language floor: C++14. The library uses no C++17 language or library
 * feature, and `make check-cxx14` builds and runs the test suites at
 * -std=c++14 to keep it that way. TINYMIND_CPLUSPLUS is the language level in
 * effect; MSVC reports 199711L in __cplusplus unless /Zc:__cplusplus is given,
 * so it reads _MSVC_LANG there.
 */
#if defined(_MSVC_LANG)
#define TINYMIND_CPLUSPLUS _MSVC_LANG
#else
#define TINYMIND_CPLUSPLUS __cplusplus
#endif

#if TINYMIND_CPLUSPLUS < 201402L
#error "tinymind requires C++14 or later (for example -std=c++14)."
#endif

/*
 * TINYMIND_NOINLINE keeps a function out of line. A kernel uses it on a
 * rarely taken fallback so that the common path stays small enough to be
 * inlined into its caller, where the constants of a const layer object fold
 * into it (see QAdd::forward).
 */
#if defined(_MSC_VER)
#define TINYMIND_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define TINYMIND_NOINLINE __attribute__((noinline))
#else
#define TINYMIND_NOINLINE
#endif

/*
 * TINYMIND_COLD marks a function that hardly ever runs: GCC and Clang build
 * it for size at every optimization level, and treat the branch that calls
 * it as unlikely (see detail::exactForward in qexactsum.hpp).
 */
#if defined(__GNUC__) || defined(__clang__)
#define TINYMIND_COLD __attribute__((cold))
#else
#define TINYMIND_COLD
#endif

/*
 * TINYMIND_ALWAYS_INLINE inlines a small helper that a kernel calls from
 * more than one place, where a compiler would otherwise keep it out of line
 * and pass its results through memory (see convSingleChannelBlock in
 * qconv2d.hpp, whose four accumulators Clang otherwise returned through the
 * stack). An unoptimized GCC or Clang build (-O0, as the coverage and MSan
 * builds are) keeps it an ordinary inline function: forced inlining gains
 * nothing there, and gcov does not count the lines of a body that was
 * force-inlined at -O0, so the coverage gate reported them unexecuted.
 */
#if defined(_MSC_VER)
#define TINYMIND_ALWAYS_INLINE __forceinline
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__OPTIMIZE__)
#define TINYMIND_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define TINYMIND_ALWAYS_INLINE inline
#endif

/*
 * TINYMIND_ARM_SAT is 1 when the int8 kernels may saturate with __ssat /
 * __usat from <arm_acle.h> (a core with the saturation instructions), and 0
 * when they clamp in plain C++, with the same results. GCC before 8 ships an
 * <arm_acle.h> that does not compile as C++ (its coprocessor intrinsics
 * convert void pointers implicitly), and the Arduino Mbed OS cores still
 * build with GCC 7.2, so it is not used there.
 */
#if defined(__ARM_FEATURE_SAT) && \
    !(defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 8)
#define TINYMIND_ARM_SAT 1
#else
#define TINYMIND_ARM_SAT 0
#endif

/*
 * Platform feature gates for tinymind.
 *
 * All TINYMIND_ENABLE_* macros default to 0 so that a freestanding embedded
 * build (no FPU, no full C++ stdlib, no C runtime rand()) compiles out of
 * the box. Hosted users opt in via -DTINYMIND_ENABLE_FLOAT=1, etc.
 *
 * The five gates are orthogonal — float-as-ValueType, namespace std::,
 * file I/O, ostream, and rand() are independently available on different
 * embedded toolchains.
 *
 * TINYMIND_ENABLE_FLOAT       - float/double as ValueType: float/double
 *                               specializations of ValueParser /
 *                               ValueConverter, plus float optimizers and
 *                               Xavier initialization. Requires float
 *                               arithmetic (FPU or softfp). Does NOT by
 *                               itself pull in <cmath>; only sites that
 *                               actually need transcendental functions
 *                               (sqrt, pow) do, gated additionally by
 *                               TINYMIND_ENABLE_STD.
 *
 * TINYMIND_ENABLE_STD         - namespace std:: and standard headers
 *                               (<cmath>, <type_traits>) are available.
 *                               Off by default for embedded toolchains
 *                               that ship a stripped-down or alternate
 *                               C++ stdlib. When off, tinymind uses its
 *                               own minimal trait equivalents in
 *                               tinymind_traits.hpp and avoids any
 *                               <cmath> dependency.
 *
 * TINYMIND_ENABLE_HOSTED_IO   - File I/O serialization in nnproperties.hpp
 *                               (NetworkPropertiesFileManager and friends),
 *                               which pulls in <fstream> and <vector>, plus
 *                               <cstdlib> / <cstdio> for parsing helpers.
 *
 * TINYMIND_ENABLE_OSTREAMS    - <ostream> support in qformat.hpp and other
 *                               debug-printing paths.
 *
 * TINYMIND_ENABLE_HOSTED_RAND - <cstdlib> rand() / RAND_MAX availability,
 *                               used by the Xavier initializers. Everything
 *                               else that draws random numbers (Dropout,
 *                               ScheduledSampling, UniformRandomWeights)
 *                               has its own generator, in random.hpp.
 *
 * TINYMIND_ENABLE_QUANTIZATION - Post-training int8 quantization path
 *                                (qaffine.hpp + parallel Q* layer family).
 *                                Distinct from QValue Q-format: introduces
 *                                runtime per-tensor scale/zero-point and
 *                                int32 accumulators with integer
 *                                requantization between layers. Off by
 *                                default; existing fixed-point and float
 *                                pipelines are unaffected.
 *
 * TINYMIND_SINGLE_ROUNDING    - How the int8 path rounds when it rescales
 *                                an int32 value with a right shift. 0 (the
 *                                default): twice, as TensorFlow Lite Micro
 *                                did until December 2026. 1: once, as it
 *                                does by default since then. One rescale
 *                                differs by at most one step between the
 *                                two. Set it for the whole program: files
 *                                built with different settings must not be
 *                                linked together. See qaffine.hpp.
 *
 * TINYMIND_ENABLE_FP16        - Half-precision storage tier (fp16 + bf16).
 *                                Provides software IEEE-754 binary16 and
 *                                bfloat16 storage types in
 *                                tinymind_fp16.hpp, with float promotion
 *                                helpers used by qbridge.hpp. Storage only
 *                                in this phase; no SIMD specializations.
 *                                Requires TINYMIND_ENABLE_FLOAT for the
 *                                conversion paths.
 *
 * TINYMIND_ENABLE_INT16_ACCUM - Wider-precision carry-state for the
 *                                quantized recurrent layers (QLSTM /
 *                                QGRU). When on, QLSTM cells and
 *                                long-sequence accumulator paths can be
 *                                instantiated with int16 cell-state
 *                                storage to retain dynamic range across
 *                                long unroll horizons. Pure storage gate;
 *                                no SIMD implications. Off by default to
 *                                keep deployable footprints tight.
 *
 * Phase 14 SIMD capability gates. Each names an ISA extension, never a
 * CPU model. The scalar fallback is the default body of every layer, so
 * leaving all gates off produces the same bytes the pre-Phase-14 build
 * emitted. Gates honor Arm's architectural prerequisite chain (each
 * dependent gate's header opens with a static_assert that the
 * prerequisite is also on); misconfiguration fails at compile time
 * rather than producing silent miscompiles.
 *
 * TINYMIND_ENABLE_SIMD_NEON          - Armv7 / Armv8-A Advanced SIMD
 *                                       baseline (VMULL, VPADDL). Implicit
 *                                       prerequisite for every other Arm
 *                                       application-class gate.
 * TINYMIND_ENABLE_SIMD_NEON_DOTPROD  - Armv8.2-A FEAT_DotProd (SDOT/UDOT).
 *                                       Requires SIMD_NEON. Headline int8
 *                                       MAC accelerator on Arm.
 * TINYMIND_ENABLE_SIMD_NEON_FP16     - Armv8.2-A FEAT_FP16 vector forms.
 *                                       Requires SIMD_NEON. Pairs with the
 *                                       Phase 9 fp16_t storage tier.
 * TINYMIND_ENABLE_SIMD_SVE           - Scalable Vector Extension,
 *                                       vector-length-agnostic loops.
 *                                       Requires SIMD_NEON (per GCC
 *                                       AArch64 docs: "+sve also enables
 *                                       Advanced SIMD and floating-point
 *                                       instructions").
 * TINYMIND_ENABLE_SIMD_SVE2          - SVE2 superset. Requires SIMD_SVE.
 * TINYMIND_ENABLE_SIMD_HELIUM_MVE_I  - Armv8.1-M MVE-I (integer Helium).
 *                                       M-profile only; mutually
 *                                       exclusive with SIMD_NEON / SVE.
 * TINYMIND_ENABLE_SIMD_HELIUM_MVE_F  - Armv8.1-M MVE-F (float Helium).
 *                                       Independent of MVE-I per Arm
 *                                       Helium docs (a core may
 *                                       implement either alone).
 * TINYMIND_ENABLE_SIMD_RVV          - RISC-V Vector extension (RVV 1.0),
 *                                       V or any embedded subset from
 *                                       Zve32x up. Requires the target to
 *                                       define __riscv_vector.
 * TINYMIND_ENABLE_SIMD_ARM_DSP       - AArch32 DSP extension (SMLAD /
 *                                       SXTB16 packed int16 MACs) on
 *                                       Cortex-M4 / M7 / M33 / M35P /
 *                                       M55 / M85. Requires the target to
 *                                       define __ARM_FEATURE_DSP; absent
 *                                       on M0 / M0+ / M3 / M23.
 * TINYMIND_ENABLE_SIMD_AVX2         - x86 AVX2 + SSSE3 baseline
 *                                       (PMADDUBSW path).
 * TINYMIND_ENABLE_SIMD_AVX_VNNI      - 256-bit AVX-VNNI (VPDPBUSD on
 *                                       Alder Lake+). Requires
 *                                       SIMD_AVX2. Note: AVX-VNNI is
 *                                       independent of AVX-512 VNNI; a
 *                                       CPU may ship one without the
 *                                       other.
 * TINYMIND_ENABLE_SIMD_AVX512F       - AVX-512 foundation.
 * TINYMIND_ENABLE_SIMD_AVX512_VNNI   - AVX-512-VNNI. Requires
 *                                       SIMD_AVX512F.
 *
 * TINYMIND_ENABLE_OPENMP             - Optional `#pragma omp parallel
 *                                       for` over the output-channel
 *                                       dim of conv layers. Orthogonal
 *                                       to every SIMD gate. Caller must
 *                                       pass `-fopenmp` to the compiler.
 */

#ifndef TINYMIND_ENABLE_FLOAT
#define TINYMIND_ENABLE_FLOAT 0
#endif

#ifndef TINYMIND_ENABLE_STD
#define TINYMIND_ENABLE_STD 0
#endif

#ifndef TINYMIND_ENABLE_HOSTED_IO
#define TINYMIND_ENABLE_HOSTED_IO 0
#endif

#ifndef TINYMIND_ENABLE_OSTREAMS
#define TINYMIND_ENABLE_OSTREAMS 0
#endif

#ifndef TINYMIND_ENABLE_HOSTED_RAND
#define TINYMIND_ENABLE_HOSTED_RAND 0
#endif

#ifndef TINYMIND_ENABLE_QUANTIZATION
#define TINYMIND_ENABLE_QUANTIZATION 0
#endif

#ifndef TINYMIND_SINGLE_ROUNDING
#define TINYMIND_SINGLE_ROUNDING 0
#endif
#if (TINYMIND_SINGLE_ROUNDING != 0) && (TINYMIND_SINGLE_ROUNDING != 1)
#error "TINYMIND_SINGLE_ROUNDING must be 0 or 1."
#endif

/*
 * TINYMIND_CHECK_QVALUE_OVERFLOW reports every QValue operator whose result
 * does not fit its format and wraps, which no sanitizer does: the program
 * defines void tinymind::onQValueOverflow(), and the operators call it. A
 * build for finding such a place, not for shipping; results are the same.
 */
#ifndef TINYMIND_CHECK_QVALUE_OVERFLOW
#define TINYMIND_CHECK_QVALUE_OVERFLOW 0
#endif

#ifndef TINYMIND_ENABLE_FP16
#define TINYMIND_ENABLE_FP16 0
#endif

#ifndef TINYMIND_ENABLE_INT16_ACCUM
#define TINYMIND_ENABLE_INT16_ACCUM 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_NEON
#define TINYMIND_ENABLE_SIMD_NEON 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_NEON_DOTPROD
#define TINYMIND_ENABLE_SIMD_NEON_DOTPROD 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_NEON_FP16
#define TINYMIND_ENABLE_SIMD_NEON_FP16 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_SVE
#define TINYMIND_ENABLE_SIMD_SVE 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_SVE2
#define TINYMIND_ENABLE_SIMD_SVE2 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_HELIUM_MVE_I
#define TINYMIND_ENABLE_SIMD_HELIUM_MVE_I 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_HELIUM_MVE_F
#define TINYMIND_ENABLE_SIMD_HELIUM_MVE_F 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_ARM_DSP
#define TINYMIND_ENABLE_SIMD_ARM_DSP 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_RVV
#define TINYMIND_ENABLE_SIMD_RVV 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_AVX2
#define TINYMIND_ENABLE_SIMD_AVX2 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_AVX_VNNI
#define TINYMIND_ENABLE_SIMD_AVX_VNNI 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_AVX512F
#define TINYMIND_ENABLE_SIMD_AVX512F 0
#endif

#ifndef TINYMIND_ENABLE_SIMD_AVX512_VNNI
#define TINYMIND_ENABLE_SIMD_AVX512_VNNI 0
#endif

#ifndef TINYMIND_ENABLE_OPENMP
#define TINYMIND_ENABLE_OPENMP 0
#endif
