# unit_test

One Boost.Test suite per directory; each builds with `make clean && make && make run`
and needs `BOOST_HOME`. Repo-wide rules are in the root `AGENTS.md`; long-form
descriptions of each suite are in `docs/ARCHITECTURE.md`.

`nn/` (NN correctness), `qformat/` (QValue runtime + `static_assert`), `qformat_oracle/` (differential oracle vs an exact 128-bit reference; known-defect ratchet; operation chains; nightly seeded soak via `make oracle-soak`), `exhaustive/` (every input of small domains: LUT activations per format, requantizer fast paths, int8 dot per SIMD lane, softmax rows, layernorm sqrt; built `-O2`; `make full` = every int32, nightly), `qlearn/`, `quantization/` (int8 path), `embedded/` (cross-corner regression matrix + `simd_prereq_regressions`), `integration/` (Phase 16 golden-byte exemplar suite; int8 exemplars plus the Q16.16 ANFIS one), `pinn/`, `ltc/`, `cfc/`, `overflow/` (the fixed-point half of the library built with `TINYMIND_CHECK_QVALUE_OVERFLOW`, on values from the whole range of each format).

Suites not named above: `kan/` (KAN layers, including the fixed-point step-rounding case), `dual/` (forward-mode automatic differentiation: `Dual`, `MultiDual`, the dual activations), `lookuptable/` (the LUT interpolation helpers, `UniformRandomWeights`, and `floatingPointTransferFunctions.hpp`, which cannot be included in `nn/` because that suite specializes the same templates).

Rules that bite here:

- `nn/rounded_once_tests.hpp` checks `detail::RoundedOnce` against exact arithmetic over ten formats, and that Adam, RMSprop and L2 decay neither drift nor favor a sign under the default policies.
- `nn/exact_sum_tests.hpp` checks `detail::ExactSum` and its relatives against 128-bit integers over eleven formats, and every layer that sums products with inputs for which rounding each product, or adding in the format, gives another answer. A new Q-format layer adds a case.
- `nn/sgd_step_rounding_tests.hpp` and `nn/momentum_rounding_tests.hpp` pin the rounding of every SGD update site. A new trainable layer adds a case to both; planting a floored or toward-zero gradient step must fail a test.
- `nn/output_error_range_tests.hpp` covers output errors too large for the fixed-point format and percentages in formats that cannot hold 100. A new trainable output layer or loss adds a case.
- `nn/wide_mean_tests.hpp` covers means whose sum or count leaves the fixed-point format (average pools, the ternary threshold, batch statistics, mean squared error), with inputs at both ends of the format. A new layer that averages adds a case.
- `overflow/` runs every Q-format layer, activation, loss, optimizer and network on values from the whole range of its format and fails if one `QValue` operator wraps, then compares the results with `double`. A new Q-format layer, activation, loss or optimizer adds a case to both halves; never fix a reported wrap by narrowing the test's values.
- `nn/training_contract_tests.hpp` holds every trainable layer and network to one convention: a delta is minus the derivative of the loss, `backward()` and `getInputDeltas()` match finite differences, and a positive learning rate lowers the loss. A new trainable layer adds a case.
- Under C++14 a test that uses a `static constexpr` member by reference (`BOOST_TEST(T::N == 3u)` binds by reference) must copy it to a local first.
- `embedded/` and `formal/` have their own `AGENTS.md`.
