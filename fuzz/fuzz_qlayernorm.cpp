/*
 * libFuzzer harness for the int8 QLayerNorm1D compute kernel.
 *
 * Rationale: tinymind has no runtime deserialization surface -- weights are
 * baked in as const arrays by the offline importers, so there is no parser to
 * fuzz. The real input-dependent risk is *arithmetic* in the int8 layers fed
 * adversarial activation tensors and quantization parameters: the exact class
 * of bug that fixed-input unit tests miss (e.g. an int32
 * overflow that only a near-zero-variance row triggers).
 *
 * This harness drives QLayerNorm1D::forward with fuzz-derived input, gamma,
 * beta and output scale, under ASan+UBSan. Short/empty inputs decay to
 * constant (zero-variance) rows on purpose -- that is the pathological case
 * that inflates inv_stddev. Quantization parameters are built through the same
 * helpers the importers use, so findings are reachable in real deployments,
 * not artifacts of impossible parameter values.
 *
 * Properties checked on every input (a failure traps):
 *   1. Accuracy: each output is the exact value of
 *      gamma * (x - mean) / sqrt(var + eps) + beta, rounded to the nearest
 *      output step and clamped.
 *   2. Constant rows: a row with zero variance outputs exactly
 *      clamp(beta + zero point) for each feature.
 *   3. Shift invariance: adding a constant to a row leaves the output
 *      unchanged bit for bit.
 *
 * Build/run: see fuzz/Makefile (`make fuzz` / `make fuzz-ci`).
 *
 * Copyright (c) Dan McLeran. MIT (see LICENSE.txt).
 */
#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <cmath>

#include "qlayernorm.hpp"
#include "fuzz_check.hpp"

using tinymind::QLayerNorm1D;
using tinymind::quantizeLayerNormGamma;
using tinymind::quantizeLayerNormBeta;
using tinymind::buildQLayerNormOutputParams;

namespace {

// Linear byte cursor. Reads past the end return 0, so short inputs exercise
// constant/zero-variance rows rather than being rejected.
struct ByteReader
{
    const uint8_t* p;
    size_t n;
    size_t i;

    explicit ByteReader(const uint8_t* data, size_t size) : p(data), n(size), i(0) {}

    uint8_t u8() { return (i < n) ? p[i++] : static_cast<uint8_t>(0); }
    int8_t  i8() { return static_cast<int8_t>(u8()); }

    // Map a byte to a float in [lo, hi].
    float f(float lo, float hi) { return lo + (static_cast<float>(u8()) / 255.0f) * (hi - lo); }
};

template<std::size_t R, std::size_t F>
void run(ByteReader& br)
{
    int8_t  input[R * F];
    int8_t  output[R * F];
    int16_t gamma_int[F];
    int32_t beta_int[F];
    float   gamma_f[F];
    float   beta_f[F];

    for (std::size_t k = 0; k < R * F; ++k) { input[k] = br.i8(); output[k] = 0; }
    for (std::size_t k = 0; k < F; ++k)     { gamma_f[k] = br.f(-4.0f, 4.0f); }
    for (std::size_t k = 0; k < F; ++k)     { beta_f[k]  = br.f(-2.0f, 2.0f); }

    // A small positive output scale spanning the realistic range.
    const float output_scale = br.f(1.0f / 4096.0f, 1.0f);

    int32_t gamma_exponent = 0;
    TINYMIND_FUZZ_CHECK(quantizeLayerNormGamma(gamma_f, F, gamma_int, gamma_exponent));
    quantizeLayerNormBeta(beta_f, F, output_scale, beta_int);

    int32_t out_mult = 0;
    int32_t out_shift = 0;
    buildQLayerNormOutputParams(output_scale, gamma_exponent, out_mult, out_shift);

    QLayerNorm1D<int8_t, int8_t, R, F> ln;
    ln.gamma = gamma_int;
    ln.beta = beta_int;
    // Any power of two from the smallest epsilon to the largest.
    ln.epsilon_q16 = static_cast<int64_t>(1) << (br.u8() % 47u);
    ln.output_multiplier = out_mult;
    ln.output_shift = out_shift;
    ln.output_zero_point = 0;
    ln.qmin = -128;
    ln.qmax = 127;

    // Read after every pre-existing field, so archived corpus inputs decode
    // as they did before. One bit flattens every row to its first element, so the zero-variance
    // branch is reached by design rather than only by short inputs.
    const bool constant_rows = (br.u8() & 0x01) != 0;
    if (constant_rows)
    {
        for (std::size_t k = 0; k < R * F; ++k) { input[k] = input[(k / F) * F]; }
    }

    ln.forward(input, output);
    tinymind_fuzz::emit(output, sizeof(output));

    for (std::size_t r = 0; r < R; ++r)
    {
        const int8_t* in  = input  + r * F;
        const int8_t* out = output + r * F;

        double mean = 0.0;
        for (std::size_t i = 0; i < F; ++i) { mean += in[i]; }
        mean /= static_cast<double>(F);
        double variance = 0.0;
        for (std::size_t i = 0; i < F; ++i) { variance += (in[i] - mean) * (in[i] - mean); }
        variance /= static_cast<double>(F);
        const double epsilon = std::min(static_cast<double>(ln.epsilon_q16) / 65536.0, std::ldexp(1.0, 30));
        const double denom = std::sqrt(variance + epsilon);

        for (std::size_t i = 0; i < F; ++i)
        {
            const double gamma_real = std::ldexp(static_cast<double>(gamma_int[i]), gamma_exponent - 14);
            double want = gamma_real * (in[i] - mean) / denom / static_cast<double>(output_scale) +
                          static_cast<double>(beta_int[i]) +
                          static_cast<double>(ln.output_zero_point);
            if (want < -128.0) { want = -128.0; }
            if (want > 127.0)  { want = 127.0; }
            TINYMIND_FUZZ_CHECK(std::fabs(static_cast<double>(out[i]) - want) <= 0.501);

            if (constant_rows)
            {
                int32_t expect = beta_int[i] + ln.output_zero_point;
                if (expect < -128) { expect = -128; }
                if (expect > 127)  { expect = 127; }
                TINYMIND_FUZZ_CHECK(out[i] == expect);
            }
        }
    }

    // Shift every row by one constant, kept only where every value stays in
    // range.
    int32_t delta = (static_cast<int32_t>(br.u8()) % 33) - 16;
    for (std::size_t r = 0; r < R && delta != 0; ++r)
    {
        for (std::size_t i = 0; i < F; ++i)
        {
            const int32_t moved = static_cast<int32_t>(input[r * F + i]) + delta;
            if (moved < -128 || moved > 127) { delta = 0; }
        }
    }
    int8_t shifted_in[R * F];
    int8_t shifted_out[R * F];
    for (std::size_t k = 0; k < R * F; ++k) { shifted_in[k] = static_cast<int8_t>(input[k] + delta); }
    ln.forward(shifted_in, shifted_out);
    for (std::size_t k = 0; k < R * F; ++k)
    {
        TINYMIND_FUZZ_CHECK(shifted_out[k] == output[k]);
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    ByteReader br(data, size);

    // A few shapes: single row (variance edge cases), small and wider feature
    // counts. The first byte selects the shape so the corpus can steer it.
    switch (br.u8() & 0x03)
    {
        case 0:  run<1, 4>(br);  break;
        case 1:  run<2, 8>(br);  break;
        case 2:  run<1, 16>(br); break;
        default: run<4, 8>(br);  break;
    }
    return 0;
}
