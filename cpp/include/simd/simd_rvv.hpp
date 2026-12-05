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
 * SIMD backend: RISC-V Vector extension (RVV 1.0), down to its smallest
 * embedded profile, Zve32x.
 *
 * Gate: TINYMIND_ENABLE_SIMD_RVV. The target must define __riscv_vector:
 * the full V extension (application cores, -march=rv64gcv) or any of the
 * embedded subsets Zve32x / Zve32f / Zve64x / Zve64f / Zve64d
 * (microcontrollers, e.g. -march=rv32imc_zve32x). The kernel uses only
 * integer instructions on elements of at most 32 bits, which is what
 * Zve32x guarantees (ELEN = 32), and the ratified intrinsics
 * (<riscv_vector.h>, __riscv_ prefix).
 *
 * Like SVE, RVV code is vector-length agnostic: vsetvl gives the number of
 * elements each pass handles, from 4 bytes on a VLEN = 32 Zve32x core to
 * hundreds on a wide application core, and the same binary runs on any of
 * them. The tail needs no separate loop: the last pass simply sets a
 * shorter vl.
 *
 * Each pass loads vl int8 inputs and weights (LMUL 1), widens x - zp and w
 * to int16 (LMUL 2; x - zp spans -255..255) and multiply-accumulates them
 * into int32 lanes (LMUL 4) with tail-undisturbed policy, so lanes past a
 * short last pass keep their sums. The three groups have the same
 * SEW / LMUL ratio, so one vl serves all of them. One reduction at the end
 * sums the lanes. The result is the scalar reference's integer sum, so it
 * is bit-exact with it.
 */

#include "../tinymind_platform.hpp"

#if TINYMIND_ENABLE_SIMD_RVV

#if !defined(__riscv_vector)
#error "TINYMIND_ENABLE_SIMD_RVV requires a RISC-V target with vector instructions: the V extension or an embedded subset from Zve32x up (e.g. -march=rv64gcv or -march=rv32imc_zve32x)."
#endif

#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

// GCC 13 rejects the int32 reduction intrinsics ("invalid argument to
// built-in function") when the minimum VLEN is 32, which plain Zve32x and
// Zve32f imply; GCC 14 and Clang accept them. That build folds the lanes
// with slides instead. Defining TINYMIND_RVV_FOLD_REDUCTION to 1 forces the
// fold anywhere, which is how check-simd-rvv keeps it tested with compilers
// that do not need it.
#ifndef TINYMIND_RVV_FOLD_REDUCTION
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ < 14) && (__riscv_v_min_vlen < 64)
#define TINYMIND_RVV_FOLD_REDUCTION 1
#else
#define TINYMIND_RVV_FOLD_REDUCTION 0
#endif
#endif

namespace tinymind { namespace simd { namespace rvv {

    inline int32_t int8DotWithZeroPoint(const int8_t* x, const int8_t* w,
                                        std::size_t n, int8_t zp)
    {
        const std::size_t vlmax = __riscv_vsetvlmax_e32m4();
        vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);

        std::size_t i = 0;
        while (i < n)
        {
            const std::size_t vl = __riscv_vsetvl_e8m1(n - i);
            const vint8m1_t xv = __riscv_vle8_v_i8m1(x + i, vl);
            const vint8m1_t wv = __riscv_vle8_v_i8m1(w + i, vl);
            const vint16m2_t xz = __riscv_vwsub_vx_i16m2(xv, zp, vl);
            const vint16m2_t ww = __riscv_vsext_vf2_i16m2(wv, vl);
            // Tail-undisturbed: a last pass with a shorter vl leaves the
            // sums in the lanes above it alone.
            acc = __riscv_vwmacc_vv_i32m4_tu(acc, ww, xz, vl);
            i += vl;
        }

#if TINYMIND_RVV_FOLD_REDUCTION
        // VLMAX is a power of two: add the upper half of the live lanes onto
        // the lower half until one lane is left.
        std::size_t live = vlmax;
        while (live > 1u)
        {
            live >>= 1;
            const vint32m4_t upper = __riscv_vslidedown_vx_i32m4(acc, live, live);
            acc = __riscv_vadd_vv_i32m4(acc, upper, live);
        }
        return __riscv_vmv_x_s_i32m4_i32(acc);
#else
        const vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
        const vint32m1_t sum = __riscv_vredsum_vs_i32m4_i32m1(acc, zero, vlmax);
        return __riscv_vmv_x_s_i32m1_i32(sum);
#endif
    }

    /** VLEN in bits, as the hardware (or emulator) reports it. */
    inline std::size_t vectorBits()
    {
        return __riscv_vsetvlmax_e8m1() * 8u;
    }

} } } // namespace tinymind::simd::rvv

#endif // TINYMIND_ENABLE_SIMD_RVV
