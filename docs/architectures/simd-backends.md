---
title: SIMD Backends
layout: default
parent: Architectures
nav_order: 7
---

# SIMD Backends

> **Real-world use:** one int8 keyword-spotter ships to two targets — a Cortex-M55 with Helium and an application-class core with NEON. A single `-march=` flag selects the matching SIMD path at build time; the `output_checksum` is identical to the scalar build, so the only thing that changes is throughput. The numerics never move.

tinymind ships ISA-capability-gated SIMD specializations in the inner reduction loop of the int8 affine layer family (`QDense`, `QConv2D`, `QConv2DPerChannel`). The library never sniffs the CPU. Every backend lives behind a `TINYMIND_ENABLE_SIMD_*` preprocessor gate, every gate defaults to `0`, and with all gates off the layer bodies fall back to a scalar dispatch that emits **byte-identical** output to the scalar reference.

![SIMD backend comparison]({{ site.baseurl }}/assets/plots/simd_backends.png)

*`examples/perf_matrix` (`make report && make plot`): per-call throughput across backends. The `output_checksum` is identical across all of them — the speedup is free of any numerical change.*

## Design rules

1. **Gates name ISA extensions, never CPU models.** A Cortex-A55 configured without NEON simply does not set `SIMD_NEON=1`; the library has no Cortex-A55 special case.
2. **Compile-time only.** No `cpuid`, `getauxval`, `__builtin_cpu_supports`, or `#ifdef __ARM_NEON` auto-detection in library headers. The build system translates `-march=` flags into matching `TINYMIND_ENABLE_SIMD_*=1` defines. Fat-binary dispatch is the caller's problem.
3. **Bit-exactness on the integer paths.** Every integer SIMD backend is bit-exact with the scalar reference: int8 × int8 products fit in int16, accumulation preserves full int32 precision regardless of lane order, and the zero-point correction is folded into the final scalar subtract. Float SIMD reductions (`SIMD_NEON_FP16`, `SIMD_HELIUM_MVE_F`) are not bit-exact with scalar — the invariant applies only to the integer paths.
4. **Scalar fallback is the deployable freestanding default.** `unit_test/embedded/Makefile` builds a `simd_disabled` corner (every `SIMD_*=0`, `QUANT=1 FLOAT=0 STD=0`) to lock the byte-identical invariant at the deployable shape.

## Gate matrix

All default `0`. Set both the gate and the matching `-march=` flag.

| Gate | ISA extension | Notes |
|---|---|---|
| `TINYMIND_ENABLE_SIMD_NEON` | Armv8-A NEON (Adv. SIMD) | Baseline Arm 128-bit vector path |
| `TINYMIND_ENABLE_SIMD_NEON_DOTPROD` | NEON + FEAT_DotProd | Armv8.2-A `sdot` / `udot`. Highest int8 throughput on Cortex-A55 / A76 / A510 / A710 / A715 |
| `TINYMIND_ENABLE_SIMD_NEON_FP16` | NEON + FEAT_FP16 | Armv8.2-A vector half-precision arithmetic. Used by `mixed_precision_kws` |
| `TINYMIND_ENABLE_SIMD_SVE` | Scalable Vector Extension | Width-agnostic, predicate-driven |
| `TINYMIND_ENABLE_SIMD_SVE2` | SVE2 | Adds the int8 dot-product instructions Arm's server-class cores ship |
| `TINYMIND_ENABLE_SIMD_HELIUM_MVE_I` | Armv8.1-M Helium MVE-I | M-profile integer vector (Cortex-M55 / M85). Mutually exclusive with NEON / SVE |
| `TINYMIND_ENABLE_SIMD_HELIUM_MVE_F` | Armv8.1-M Helium MVE-F | M-profile float vector. Same exclusivity rule |
| `TINYMIND_ENABLE_SIMD_ARM_DSP` | AArch32 DSP extension | Cortex-M4 / M7 / M33 / M35P. `SMLAD` does two int16 MACs per cycle; four int8 values per word load, widened with `SXTB16`. Requires `__ARM_FEATURE_DSP`. Clang bare-metal defaults to strict alignment, so pass `-munaligned-access` or word loads split into byte loads |
| `TINYMIND_ENABLE_SIMD_RVV` | RISC-V Vector extension (RVV 1.0) | The full V extension or any embedded subset from Zve32x up (ELEN 32, the profile RISC-V microcontrollers ship). Vector-length agnostic, like SVE: one binary runs at any VLEN. Requires a target that defines `__riscv_vector` |
| `TINYMIND_ENABLE_SIMD_AVX2` | x86 AVX2 | 256-bit baseline. Avoids `PMADDUBSW` (saturates on pair-sum) |
| `TINYMIND_ENABLE_SIMD_AVX_VNNI` | AVX2 + AVX-VNNI | Tiger Lake / Alder Lake / Raptor Lake — `VPDPBUSD` over 256-bit vectors |
| `TINYMIND_ENABLE_SIMD_AVX512F` | AVX-512 Foundation | 512-bit baseline |
| `TINYMIND_ENABLE_SIMD_AVX512_VNNI` | AVX-512 + VNNI | Ice Lake / Sapphire Rapids — `VPDPBUSD` over 512-bit vectors. Highest int8 throughput on x86 server-class |
| `TINYMIND_ENABLE_OPENMP` | OpenMP runtime | Orthogonal to every SIMD gate. Parallelizes the output-filter loop in `QConv2D` / `QConv2DPerChannel` via `TINYMIND_PARALLEL_FOR_OUTER` in `cpp/include/threading.hpp`. Caller passes `-fopenmp` separately |

## Prerequisite chain

Each `cpp/include/simd/simd_*.hpp` header opens with a `static_assert` enforcing Arm's documented dependency table:

- `DOTPROD` requires `NEON`
- `SVE` / `SVE2` require `NEON`
- `FP16` (vector) requires `NEON`
- `AVX_VNNI` requires `AVX2`
- `AVX512_VNNI` requires `AVX512F`
- `HELIUM_MVE_I` and `HELIUM_MVE_F` are M-profile only — mutually exclusive with `NEON` and `SVE`
- `RVV` requires a RISC-V target with vector instructions: the header `#error`s unless the toolchain defines `__riscv_vector` (`-march=rv64gcv`, `-march=rv32imc_zve32x`, ...)
- `ARM_DSP` requires a target with the DSP extension: the header `#error`s unless the toolchain defines `__ARM_FEATURE_DSP`, so enabling it for a Cortex-M0+ or an AArch64 build fails at compile time rather than at link time on a missing intrinsic

Misconfiguration like `DOTPROD=1, NEON=0` fails at compile time with a readable message. The `simd_prereq_regressions` make target in `unit_test/embedded/Makefile` locks the regression by checking that misconfigured builds fail.

## Backend precedence

The public entry point is `tinymind::simd::int8DotWithZeroPoint` in [`cpp/include/simd/simd_dispatch.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/include/simd/simd_dispatch.hpp), plus a templated `dotProductWithZeroPoint<Input, Weight, Accum>` that specializes on `int8_t / int8_t / int32_t`. When multiple gates are enabled in the same build, dispatch resolves to the strongest:

- **x86:** `AVX512_VNNI > AVX512F > AVX_VNNI > AVX2 > scalar`
- **RISC-V:** `RVV > scalar`
- **Arm:** `SVE > NEON_DOTPROD > NEON > HELIUM_MVE_I > ARM_DSP > scalar`. SVE comes first because its gate requires the NEON gate, so anywhere later it could never be selected. Every Helium core also has the DSP extension, and MVE's 16-lane reduction beats SMLAD's two lanes

`tinymind::simd::activeBackendName()` returns the resolved choice as a `const char*` for benchmark reports.

## Bit-exactness invariant — why it matters

The integer SIMD backends produce byte-identical output to the scalar reference for any input. The integration suite (`unit_test/integration/`) leans on this: each exemplar's `make golden` mode emits an int8 byte stream, and the integration test asserts that stream matches a baked-in expected string. Because the inference path is deterministic and the SIMD backends are bit-exact, the same expected string passes regardless of which gate combination the example binary was built with. Any silent drift in `qaffine.hpp`, `qcalibration.hpp`, or any SIMD specialization that claims bit-exactness trips the test.

The AVX2 backend deliberately avoids `PMADDUBSW`: that instruction saturates on the pair-sum step, which would break the bit-exactness guarantee on pathological inputs. AVX-VNNI and AVX-512-VNNI use the canonical uint8-shift trick so `VPDPBUSD` reduces a uint8 / int8 product exactly.

One kernel goes beyond the inner dot product. A single-channel convolution, such as the 3×3 stem of a keyword-spotting CNN, has dot products of nine taps, too short for any backend's dot product to pay off. With AVX2 (and so also with the AVX-512 gates, which enable AVX2 in any real build) `QConv2D` runs those layers eight filters per vector instead: each output pixel is one vector of eight int32 sums, built two taps at a time with `_mm256_madd_epi16` from input pairs widened once per output row, then requantized eight lanes at once with the same arithmetic and per-filter clamp as the scalar requantizer, so the result is bit-exact. A layer with a requantizer that has no fast form falls back to the scalar kernel. On an x86 host this took the int8 KWS CNN from 13.5k to 3.9k ns at `-O3` ([benchmarks]({{ site.baseurl }}/benchmarks#on-an-x86-host)).

## How the backends are validated

Every Arm backend, the RISC-V vector backend and AVX2 are executed in CI, not just compiled, and each is checked bit-exact against the scalar reference (the float gates against a model of their own lane arithmetic). These are blocking checks on every pull request:

| Backends | Where they run | What is checked |
|---|---|---|
| AVX2 | GitHub x86 runner | int8 suites under ASan+UBSan with the backend dispatched, a scalar-vs-AVX2 differential fuzz harness, and a Clang build |
| NEON, NEON dot product, NEON fp16, SVE | GitHub arm64 runner; SVE also under `qemu-aarch64` at 128-, 256-, 512- and 2048-bit vectors | int8 suites and golden-output examples under ASan+UBSan with each backend dispatched; every backend also called directly against the scalar reference for every lane, every length 0-300 and every offset |
| `ARM_DSP` (SMLAD) | QEMU `mps2-an386` (Cortex-M4), bare metal | Bit-exact sweep built with GCC and with Clang, plus UBSan images in trap mode; the image must contain an `smlad`, so a silent scalar fallback fails. A CBMC proof also shows it equals the scalar reference for every input |
| `RVV` | `qemu-riscv64`: the V extension at VLEN 128, 256, 512 and 1024; Zve32x on a CPU without V at VLEN 64, 128 and 512 | The int8 dot product dispatched and called directly, bit-exact for every lane, every length 0-300 and every offset; the quantization suite with the layers dispatched to it. GCC and Clang. QEMU sets tail- and mask-agnostic elements to all ones, as hardware may |
| `HELIUM_MVE_I`, `HELIUM_MVE_F` | QEMU `mps3-an547` (Cortex-M55), bare metal | MVE-I int8 dot product dispatched and bit-exact; MVE-F fp32 dot product bit-exact against a model of its lane arithmetic; GCC, Clang and UBSan images |

The AVX-512 backends are compiled in CI (the Clang build of every example builds `perf_matrix`'s AVX-512 variants) but run only on a host that has the instructions, and AVX-VNNI is not run in CI.

Each job checks that the backend it meant to test actually ran, so a build that quietly fell back to scalar fails rather than passing. Each job was also shown to fail on planted defects before it was trusted. QEMU checks correctness only; it is not cycle-accurate. See the [README's Quality Gates](https://github.com/danmcleran/tinymind#quality-gates) for the `make` target that reproduces each one.

## Bench harness — `examples/perf_matrix/`

The bundled bench builds the same int8 `QConv2D` 3x3 + `QDense` block under each enabled gate combination and emits a single CSV per binary:

```
active_backend,conv_iters,conv_total_us,conv_us_per_call,
dense_iters,dense_total_us,dense_us_per_call,
conv_output_checksum,dense_output_checksum
```

`output_checksum` is invariant across backends when the bit-exactness invariant holds — any disagreement is a backend bug.

```sh
cd examples/perf_matrix
make            # builds scalar / avx2 / avx512f / avx512_vnni (default x86 set)
make report     # runs every binary, writes output/perf_report.csv
```

To bench an Arm gate, add a cross-target with the matching compiler:

```make
neon_dotprod:
	$(MKDIR)
	aarch64-linux-gnu-g++ $(OPT) $(WARN) -march=armv8.2-a+dotprod \
	  -o ./output/perf_matrix_neon_dotprod $(SOURCES) $(INCLUDES) \
	  $(DEFINES) -DTINYMIND_ENABLE_SIMD_NEON=1 \
	  -DTINYMIND_ENABLE_SIMD_NEON_DOTPROD=1
```

Run the resulting binary on the target hardware (or under `qemu-aarch64` for correctness checks).

## What about non-int8 layers?

tinymind specializes the int8 affine layer family because that is where the integer dot product wins big. The Q-format pipeline (`QValue<Q, F, signed>`) and float pipeline rely on compiler auto-vectorization with `-O3 -march=native` — no library-side specialization. The `SIMD_NEON_FP16` and `SIMD_HELIUM_MVE_F` float gates land via `cpp/include/simd/simd_neon_fp16.hpp`, used by the mixed-precision exemplar.

## See Also

- [Int8 Affine Quantization]({{ site.baseurl }}/architectures/int8-quantization) — the layer family these backends accelerate.
- [Mixed Precision]({{ site.baseurl }}/architectures/mixed-precision) — qbridge + fp16 storage, the consumer of the float vector gates.
- [`examples/perf_matrix/`](https://github.com/danmcleran/tinymind/tree/master/examples/perf_matrix) — bench source.
- [`cpp/include/simd/`](https://github.com/danmcleran/tinymind/tree/master/cpp/include/simd) — backend headers (one per capability).
