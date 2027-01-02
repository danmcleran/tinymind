# AGENTS.md

Guidance for coding agents working in this repository. `CLAUDE.md` imports this
file, so there is one source of truth; edit this file, not the shim.

tinymind is a **header-only C++ template library** for neural networks and
Q-learning on embedded systems. The project name is always lowercase
(`tinymind`) in prose, docs, charts and release notes; identifiers keep their
own spelling.

## Where the detail lives

This file holds the rules that apply everywhere. Each area below has its own
`AGENTS.md`; read it before changing anything in that directory.

| Working on | Read |
|---|---|
| Any header under `cpp/`: header rules, feature gates, library map | `cpp/AGENTS.md` |
| Embedded gate matrix, Arm cross-compiles, QEMU, heap-free, MSan | `unit_test/embedded/AGENTS.md` |
| Which test suite covers what | `unit_test/AGENTS.md` |
| CBMC proofs | `unit_test/formal/AGENTS.md` |
| SIMD backends, dispatch order, Arm SIMD CI | `cpp/include/simd/AGENTS.md` |
| Fuzz harnesses and corpus | `fuzz/AGENTS.md` |
| Examples, plots, re-measuring results | `examples/AGENTS.md` |
| Importers, LUT generator, ANFIS trainer | `apps/AGENTS.md` |
| On-target benchmarks, bench harness | `benchmarks/AGENTS.md` |
| Packages for CMake, PlatformIO, Arduino, Zephyr, ESP-IDF; `src/` forwarders | `packaging/AGENTS.md` |
| Any optional tier (`cpp/q*.hpp`, LTC/CfC, attention, trees, bridges) | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |

## Build & Test Commands

```bash
# Build and run all tests and examples
make check

# Build and run one test suite (every directory under unit_test/ works the same way)
cd unit_test/nn && make clean && make && make run
cd unit_test/qformat && make clean && make && make run
cd unit_test/kan && make clean && make && make run

# Run a single test binary directly
cd unit_test/nn/output && ./nn_unit_test

# Build examples individually (make release for -O3)
cd examples/xor && make clean && make
cd examples/dqn_maze && make clean && make
```

Compiler flags: `-Wall -Wextra -Werror -Wpedantic` (debug builds also add `-ggdb`; release adds `-O3`).

The `BOOST_HOME` environment variable must be set to the Boost installation path (used by unit test Makefiles).

## Hard rules

### Language floor

**Language floor is C++14** for everything in `cpp/` (and the tests/examples), enforced by `make check-cxx14` (CI job "C++14 language floor"). Most Makefiles pass no `-std`, so day-to-day builds run at the compiler default (C++17) and will not notice a C++17-only construct; `check-cxx14` is what does. No `if constexpr`, inline variables, fold expressions, structured bindings, `std::optional`/`std::variant`/`std::filesystem`, etc. in `cpp/`. A `static constexpr` data member that is read at run time (indexed, bound to a reference, address taken) needs an out-of-class definition under `#if TINYMIND_CPLUSPLUS < 201703L` (see `fft1d.hpp`); only link-time builds catch its absence, which is why the gate runs the suites and not just a syntax pass. `TINYMIND_CPLUSPLUS` (from `tinymind_platform.hpp`) reads `_MSVC_LANG` on MSVC, where `__cplusplus` lies. Public `static constexpr` constants are documented (README, Requirements) as use-by-value under C++14 rather than each carrying a definition; tests that use one by reference (`BOOST_TEST(T::N == 3u)` binds by reference) must copy it to a local or the type must define it.

### Library code

The rules for headers under `cpp/` (include `tinymind_platform.hpp` first, feature gates default to 0, `#pragma once`, no dynamic allocation, policy-based design) and the map of the library are in `cpp/AGENTS.md`.

### Constraints

**Every constraint is enforced, at compile time or at run time.** A comment that states a limit ("at most 2^25 values", "the caller has to ...") enforces nothing. Use a `static_assert` when the values are template parameters. Otherwise the function handles a bad value itself: it saturates, clamps, or refuses and returns `false`. Better still, change the interface so that the constraint disappears. Test the limit and one past it; a build that must be refused goes into the matching `*_static_regressions` target (`unit_test/embedded/AGENTS.md`).

### Fixed-point training arithmetic

- **Never write a raw `learningRate * gradient` in an SGD update.** The gradient step uses `multiplyRoundNearest` and the momentum and acceleration terms use `multiplyRoundTowardZero`, both from `cpp/include/tinymind_rounding.hpp` (the QValue overloads are in `qformat.hpp`, found by argument-dependent lookup). The default `TruncatePolicy` floors, so a raw product turns a sub-LSB step into 0 when positive and -1 LSB when negative, and every weight drifts down; in Q8.8 that stops training (#267). Rounding the momentum term to nearest instead lets a one-LSB delta reproduce itself forever (#266). The adaptive optimizers, weight decay and the Q-learning update are built from `detail::RoundedOnce` (`cpp/widearithmetic.hpp`) for the same reason: full width, rounded to nearest once; only a moment that must reach 0 decays toward zero. A network's momentum step is `detail::MomentumStep`, which also limits the result to the format.
- **Never add up rounded products.** `sum += a * b` in a `QValue` rounds every product down and wraps when the sum leaves the format, and no sanitizer reports either. A sum of products, in a forward pass or in training, goes through `detail::ExactSum` (`cpp/widearithmetic.hpp`), a sum of values through `detail::ValueTotal`, one product through `detail::LimitedProduct` and one addition through `detail::LimitedAddition`; a new layer adds a case to `unit_test/nn/exact_sum_tests.hpp`.
- A new trainable layer needs a case in `unit_test/nn/sgd_step_rounding_tests.hpp`, a new optimizer one in `unit_test/nn/rounded_once_tests.hpp`; the rules are documented in `docs/neural-networks.md`.
- **A change to training arithmetic (rounding, optimizers, update rules) is judged on every example that trains, over 10 seeds, master against branch** -- not on the example that motivated it and not on the default seed. Protocol: weight seed 1, data seeds 1 to 10, compare mean and standard deviation, and report the default-seed number as well. In #267 a first fix passed every unit test and the motivating example but broke `har_activity` and the Q16.16 LSTMs; an example whose learning rate was tuned against a bug may need retuning. See `examples/AGENTS.md`.

### Gates and checks

- **A new sanitizer or CI gate must be shown to fail before it is trusted** — plant the defect it exists to catch and confirm it is reported. `check-msan` is why this rule is written down rather than assumed: it runs at `-O0` because at `-O1` a planted uninitialized read is optimized away and the job passes while detecting nothing, so raising the level to tidy up build flags would leave the gate green and blind.
- Every build that is meant to fail to compile carries `$(EXPECT_FAIL)` (`-DTINYMIND_EXPECT_COMPILE_FAILURE=1`); `tools/filter_compile_commands.py` drops those from `compile_commands.json` before `make tidy`, so a new negative check must use it too or clang-tidy reports its planted failure as a library error.
- A green check or a zero exit status is not evidence that something happened: confirm the result directly (the log names the backend, the binary contains the instruction, the number moved).

### Style

- Allman braces: opening brace on its own line, `else` on its own line. Lambdas keep the trailing brace.
- Preserve each file's line endings. Some sources are CRLF (`cpp/neuralnet.hpp`, `cpp/activationFunctions.hpp`, `cpp/fixedPointTransferFunctions.hpp` among them) and the rest are LF; a scripted edit must not convert a file.
- New files carry the MIT header with `Copyright (c) <year> Dan McLeran` and no other copyright holder (see `cpp/include/tinymind_rounding.hpp`).
- Public-facing text (release notes, commit messages, PR bodies, docs) is full prose.

### Workflow

- `master` is PR-gated: branch, push, open a PR, wait for the required checks, squash-merge, delete the branch. Never push to `master` directly.
- Branch protection names the required checks by their literal CI job name, so renaming a required job blocks every merge until the protection rule is updated.
- Python tooling (matplotlib, numpy, importers, Bitwuzla) goes in a venv, never the system Python and never `pip install --break-system-packages`. Plots use the gitignored `.venv-plot/` at the repo root.

## Before pushing

| Change touches | Run |
|---|---|
| Anything | `make check` |
| A C++ block in `README.md` or `docs/index.md` | `make check-readme` (part of `make check`): each block must compile, run and exit with 0 |
| A header added to or removed from `cpp/` or `cpp/include/` | `python3 -I tools/gen_src_forwarders.py` (commit `src/`) |
| `cpp/` | `make check-cxx14`, `make check-clang`, `make header-selfcheck` |
| `cpp/` or `fuzz/` | `make check-ci-image` |
| `fuzz/` | `make -C fuzz agree` and `make -C fuzz check-coverage` |
| `apps/` | `make check-host-tools`, and `make -C apps/<importer> test test-random` for the changed importer, which CI runs only at night |
| Embedded corners, SIMD, sanitizers | the targets named in that directory's `AGENTS.md` |
| An example's output | re-run it, re-measure every number quoted in its README and `docs/examples/` page, regenerate its plot |

Toolchain gates at the top level:

- Two more g++-only checks hang off the top-level `make analyze`: `header-selfcheck` (HARD — each `cpp/**/*.hpp` compiled standalone behind a `tinymind_platform.hpp` prelude, and the lookup-table headers a second time with every `TINYMIND_USE_*` table gate on, since with the gates at their default of 0 they compile empty; then each section of `unit_test/embedded/header_instantiations.cpp`, which instantiates the class templates of one header with only that header included; a header that only builds via bundled include order fails, so every header carries its own `<cstddef>`/`<cstdint>` includes) and `warnings-strict` (advisory — `-Wconversion`/`-Wsign-conversion`/`-Wdouble-promotion` over the fixed-point paths).
- Two top-level clang targets cover second-toolchain conformance: `check-clang` (HARD — the embedded gate matrix plus the `CLANG_SUITES` Boost suites built and run with `clang++`) and `check-clang-avx2` (HARD — the `TSAN_SUITES` dispatch consumers with the AVX2 backend compiled in).
- `CLANG_SUITES` omits only `unit_test/integration` (it shells out to already-built example binaries, so it exits 127 on a clean tree); `check-clang-integration` (HARD) covers it instead by building the twelve exemplars it consumes with `clang++` first, which also proves the int8 pipelines are bit-exact across compilers since the goldens are shared.
- `check-clang-examples` (HARD) builds every example under `clang++` — the list is discovered from the tree rather than enumerated, so a new example is covered when it is added; it is a regression guard, since the two examples that were failing the clang build (`maze`, `dqn_maze`) were fixed in #174.
- CI runs on `ubuntu-latest`, whose compilers can be newer than the host's (Ubuntu 26.04: GCC 15 at `-march=x86-64-v3` via the amd64v3 archive variant, cppcheck 2.19, clang 21); `make check-ci-image` (podman, `tools/ci-image.sh`) runs the main gates in a container with the runner's packages on a copy of the working tree — run it before pushing a change that touches `cpp/` or `fuzz/`, and when GitHub moves `ubuntu-latest`, change `CI_IMAGE_BASE` in `tools/ci-image.sh`.
- `-march=x86-64-v3` turns FMA on, and GNU mode's default `-ffp-contract=fast` then fuses `a*b + c` at `-O2` and above, so float and double results from CI's g++ 15 differ in their last bits from the host's g++ 13 (no FMA). The fixed-point and int8 paths are unaffected, and the suites and integration goldens pass under both. A float result that is stored and compared later (a golden, a figure quoted in a README, a master-against-branch training comparison) must be produced with the same compiler on both sides, or built with `-ffp-contract=off`, as `benchmarks/tier1_onboard` does for its float training work.
- Sub-Makefiles assign `CC=g++`, but a command-line override beats a makefile assignment and propagates through `MAKEFLAGS`, so `make CC=clang++ ...` needs no sub-Makefile edits.
- `check-gcc-opt` (CI job "g++ optimized builds (-O2, -O3)") builds every suite, the embedded corners and every example with g++ `-Werror` at `-O2` and `-O3`. GCC's `-Wmaybe-uninitialized` and `-Wstringop-overflow` run in the optimizer and only appear in optimized builds, which no other gate makes of the suites; g++ 15 false positives in `qaffine.hpp`, `qadd.hpp`, `qdepthwiseconv2d.hpp` and `qpalette.hpp` reached users this way. The host's g++ may be too old to report them, so `make check-ci-image` runs it with the runner's compiler. Fix a `-Wmaybe-uninitialized` false positive by zeroing the type (default member initializers, or a constructor that value-initializes its base) or by value-initializing the declaration, as `qconv2d.hpp` does (#229), not with a pragma, which also hides a real uninitialized read. Compare the Cortex-M object code before and after: zeroing the int8 `FastAddInput`'s fields stopped `QAdd::forward` from being inlined, the change that once cost it 41% on the F411, so that type stays uninitialized and its callers read it only after `init()` returned true.
- `sanitize`, `check-gcc-opt`, `check-simd-rvv` and `helium_qemu` run their independent parts side by side: `PAR_JOBS` at a time (default 4, one per core of a CI runner), or `SAN_JOBS` for `sanitize` (default 3, because its two largest suites need 4 to 5 GB each to compile). Every part runs even if another fails, and one failed part fails the target. A part must not write where another part does, so a new one gets its own directory or its own output name.
- `check-single-rounding` runs the quantization suite (scalar and AVX2), the exhaustive suite and `examples/tflite_digits_int8` with `TINYMIND_SINGLE_ROUNDING=1`; every other target tests the default, double rounding.
- `check-msan` (HARD) runs the embedded gate corners and the fuzz corpus under MemorySanitizer at `-O0`; see `unit_test/embedded/AGENTS.md` before touching its flags.

## Tests, Examples & Apps

Full detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Per-directory rules:

- **`unit_test/`** — one Boost.Test suite per directory; map in `unit_test/AGENTS.md`.
- **`examples/`** — every runnable example writes a CSV and ships a `plot.py`; conventions in `examples/AGENTS.md`.
- **`apps/`** — host-side generators, importers and trainers; `apps/AGENTS.md`.
- **`benchmarks/`** — Arm-only on-target comparisons, not built in CI; `benchmarks/AGENTS.md`.
- **`fuzz/`** — libFuzzer harnesses with a committed corpus; `fuzz/AGENTS.md`.
