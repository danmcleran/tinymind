# tinymind's FFTs on the board

Cycles per forward transform for tinymind's FFTs on real input, measured on three Cortex-M boards:

* `QFFT1D<N>`, the int16 complex radix-2 FFT, fed the samples in its real buffer and zeros in its imaginary
  buffer;
* `QRFFT1D<N>`, the int16 real-input FFT, which returns the N/2 + 1 distinct bins at about half the work;
* `FFT1D<Q8.8, N>`, the `QValue` FFT with the Q8.8 type of the fixed-point example in the docs (`IMG=fft1d`).

`QFFT1D` and `QRFFT1D` use the same Q1.15 twiddle table from `buildQFFTTwiddles(N, ...)`. The library side is
described in [`docs/architectures/fft.md`](../../docs/architectures/fft.md).

## Boards and method

* **NUCLEO-F411RE**: STM32F411RE, Cortex-M4F at 100 MHz, 3 flash wait states with the ART accelerator on.
  Cycles from the DWT cycle counter.
* **NUCLEO-L031K6**: STM32L031K6, Cortex-M0+ at 32 MHz, 1 flash wait state. The M0+ has no DWT cycle
  counter; the board code extends SysTick to 32 bits. N stops at 512 here: three 1,024-entry int16 buffers
  would take 6 KB of the 8 KB of RAM.
* **NUCLEO-H753ZI**: STM32H753ZI, Cortex-M7 at 400 MHz, 2 flash wait states, instruction and data caches on,
  data and stack in the 128 KB DTCM. Cycles from the DWT cycle counter.
* arm-none-eabi-gcc 13.2.1, `-std=c++14`, at `-O2` and `-O3`. The board support (clock, UART, cycle counter,
  linker scripts) and the ST-LINK selection are shared with
  [`../framework_comparison_f411`](../framework_comparison_f411).
* Input: pseudo-random samples, a different frame (one of 8) on each run; full-scale int16 for `QFFT1D` and
  `QRFFT1D`, a quarter of that range for `FFT1D` (|x| < 32 in Q8.8). Each figure is the median of 33 runs after
  one untimed warm-up. On the F411 and the L031 the minimum and maximum agree with the median to within
  0.05%, so the timing does not depend on the input; on the H753 they agree to within 0.5% for `QFFT1D` and
  `QRFFT1D` and 2% for `FFT1D`.
* Each transform sits in its own `noinline` function and is timed alone. The copy of the samples into
  `QFFT1D`'s real buffer and the zeroing of its imaginary buffer are timed separately (`load_med`) and are
  not in the `QFFT1D` column; they would add 0.9 to 4.4% to it.
* The twiddle tables sit in flash, where a `const` table goes. `TW=ram` puts them in RAM instead. `FFT1D`
  copies its twiddles into the object, so its tables are always in RAM.
* Exactness: a host program (`gen_tw.cpp`) builds the twiddle tables and hashes every transform's output over
  the 8 frames. The board recomputes the hashes, and `make run` fails unless every one matches, so these
  timings are of transforms that produce the host's output bit for bit. Every result below matched.

## Results

tinymind at #285 (`FFT1D`) and #284 (`QFFT1D`, `QRFFT1D`) on the F411, at #376 on the H753, and with the fix for
#384 on the L031 (`FFT1D` there at #285). The F411's and the H753's FFT code has not changed since #285: the
fix changes only cores without `SSAT`. Cycles per forward transform.

### NUCLEO-F411RE (Cortex-M4F, 100 MHz)

| N | `QFFT1D` -O3 | `QRFFT1D` -O3 | Speedup -O3 | `QFFT1D` -O2 | `QRFFT1D` -O2 | Speedup -O2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 10,136 | 4,685 | 2.16× | 9,507 | 4,534 | 2.10× |
| 128 | 22,757 | 10,808 | 2.11× | 21,550 | 10,327 | 2.09× |
| 256 | 50,165 | 24,103 | 2.08× | 47,585 | 23,002 | 2.07× |
| 512 | 112,346 | 53,427 | 2.10× | 105,805 | 51,036 | 2.07× |
| 1024 | 233,516 | 118,027 | 1.98× | 232,323 | 112,036 | 2.07× |

At 100 MHz and `-O3`, `QRFFT1D<256>` takes 0.24 ms and `QFFT1D<256>` 0.50 ms.

### NUCLEO-L031K6 (Cortex-M0+, 32 MHz)

| N | `QFFT1D` -O3 | `QRFFT1D` -O3 | Speedup -O3 | `QFFT1D` -O2 | `QRFFT1D` -O2 | Speedup -O2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 18,808 | 9,837 | 1.91× | 20,850 | 10,256 | 2.03× |
| 128 | 41,874 | 22,275 | 1.88× | 46,648 | 22,920 | 2.04× |
| 256 | 92,668 | 48,943 | 1.89× | 103,951 | 50,601 | 2.05× |
| 512 | 202,597 | 106,603 | 1.90× | 229,413 | 111,926 | 2.05× |

At 32 MHz and `-O3`, `QRFFT1D<256>` takes 1.5 ms and `QFFT1D<256>` 2.9 ms.

### NUCLEO-H753ZI (Cortex-M7, 400 MHz)

| N | `QFFT1D` -O3 | `QRFFT1D` -O3 | Speedup -O3 | `QFFT1D` -O2 | `QRFFT1D` -O2 | Speedup -O2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 5,717 | 2,629 | 2.17× | 5,454 | 2,680 | 2.04× |
| 128 | 12,385 | 5,950 | 2.08× | 11,926 | 5,831 | 2.05× |
| 256 | 27,117 | 12,969 | 2.09× | 26,053 | 12,724 | 2.05× |
| 512 | 58,688 | 28,238 | 2.08× | 56,708 | 27,727 | 2.05× |
| 1024 | 124,400 | 61,595 | 2.02× | 123,260 | 60,477 | 2.04× |

At 400 MHz and `-O3`, `QRFFT1D<256>` takes 32 µs and `QFFT1D<256>` 68 µs. The M7 takes 1.8 to 1.9 times
fewer cycles than the F411 for the same transform.

### Twiddle tables in RAM (`TW=ram`, -O3)

| N | F411 `QFFT1D` | F411 `QRFFT1D` | Speedup | L031 `QFFT1D` | L031 `QRFFT1D` | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 9,790 | 4,388 | 2.23× | 18,328 | 9,536 | 1.92× |
| 128 | 21,593 | 10,086 | 2.14× | 40,722 | 21,638 | 1.88× |
| 256 | 47,000 | 22,276 | 2.11× | 89,980 | 47,474 | 1.90× |
| 512 | 104,300 | 48,659 | 2.14× | 196,453 | 103,151 | 1.90× |
| 1024 | 212,324 | 107,238 | 1.98× | | | |

RAM tables save 3 to 9% on the F411 and 3% on the L031. On the H753, whose flash is read through the
data cache, they make no real difference: `QFFT1D` is 1.1 to 1.4% faster with them up to N = 512 and 1.2%
slower at 1,024, and `QRFFT1D` within 0.7% either way (-O3: 5,637, 12,228, 26,736, 58,051 and 125,921 cycles
for `QFFT1D`; 2,646, 5,935, 12,972, 28,176 and 61,588 for `QRFFT1D`).

### `FFT1D<Q8.8>` (`IMG=fft1d`)

| N | F411 -O3 | F411 -O2 | L031 -O3 | L031 -O2 | H753 -O3 | H753 -O2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 15,047 | 14,844 | 39,340 | 39,833 | 11,854 | 11,960 |
| 128 | 33,787 | 33,336 | 89,790 | 90,911 | 26,837 | 27,032 |
| 256 | 74,548 | 73,936 | 202,696 | 204,691 | 60,219 | 60,791 |

`FFT1D<Q8.8, 256>` takes 6.3 ms on the 32 MHz M0+ at `-O3`. It is slower than `QFFT1D` at every size, on
every board.

## What the numbers say

* `QRFFT1D` is 1.98 to 2.16 times faster than `QFFT1D` on the Cortex-M4F at `-O3`, and 1.88 to 1.91 times on
  the Cortex-M0+, where the fix for #384 sped up the butterfly stages, most of `QFFT1D`'s time, more than `QRFFT1D`'s
  split step. Across both levels and both table placements the range is 1.88 to 2.23.
* The cost per radix-2 butterfly is smooth in N: on the F411 at `-O3`, 46 to 53 cycles for `QFFT1D`; on the
  L031, 88 to 98.
* `FFT1D<Q8.8>` costs 72 to 78 cycles per butterfly on the F411 at `-O3` and 198 to 205 on the L031, also
  smooth in N since #285 (below).
* On the Cortex-M7 at `-O3` a `QFFT1D` butterfly costs 24 to 30 cycles and an `FFT1D<Q8.8>` one 59 to 62, and
  `QRFFT1D` is 2.02 to 2.17 times faster than `QFFT1D`. The dual-issue M7 gains more on the int16 FFTs (1.8 to
  1.9 times fewer cycles than the F411) than on `FFT1D<Q8.8>` (1.24 to 1.27 times).

## What changed in #284

Before #284, `QFFT1D` and `QRFFT1D` cost 78 to 114 cycles per butterfly on the F411, and sizes with an even
number of stages (64, 256, 1,024) cost about 20% more per butterfly than 128 and 512 (up to 50% in some
builds), on both cores. Two
causes, both in GCC 13's code for the butterfly loop:

* The int16 saturation, written as early-return compares, compiled to two compare-and-branch pairs per value,
  four per butterfly. It is now one `SSAT` where the compiler reports the instruction (`__ARM_FEATURE_SAT`, as on
  the Cortex-M4) and a conditional elsewhere.
* The stage and group bookkeeping lived in registers across the inner loop, so the butterfly's own values
  were spilled to the stack: 16 stack accesses per butterfly in one build, 1 in another, and which one a
  length got changed with unrelated code. Each stage is now its own out-of-line function in which only three
  values live across the inner loop.

The outputs are unchanged: the host-side hashes for every transform and every N equal those of the earlier
code. Against the earlier results (the tables in this file's history):

* F411: `QFFT1D` 1.75 to 2.32 times faster at `-O3` and 1.67 to 2.31 times at `-O2`; `QRFFT1D` 1.64 to 2.00
  and 1.66 to 2.19 times.
* L031: `QFFT1D` 1.04 to 1.33 times faster at `-O3` and 1.03 to 1.57 times at `-O2`; `QRFFT1D` up to 1.29
  times faster at `-O3` and 1.10 to 1.15 times at `-O2`. Two L031 figures are slower: `QRFFT1D<128>` at `-O3`
  by 0.1% (27,013 against 26,987 cycles), and `QFFT1D<512>` with the tables in RAM by 5% (265,047 against
  252,922).

## What changed for #384

On a core without `SSAT` (the Cortex-M0+) the clamp to int16 is two compares and branches per value, four per
butterfly, and #284's out-of-line stage gained nothing from `SSAT` there. A scaled butterfly whose rotated
value t = w * bottom fits int16 cannot saturate (top + t lies in [-65536, 65534] and top - t in [-65535, 65535],
so both halve into int16), and the fix stores those four outputs without the clamps. The test is two compares,
`(t >> 15) + 1 <= 1` unsigned for the real and imaginary parts. The outputs are the same: a new unit test
checks `QFFT1D` against a plainly written saturating transform for N = 2 to 1,024, with unit-circle and
random full-range twiddles and inputs from small to the rails, and fails on a skip test that admits one value
too many or shifts by 16. Cores with `SSAT` keep their code, where the clamp is one instruction (tinymind-rs
measured the skip costing the F411 15 to 34%).

On the L031 against #284's figures, `QFFT1D` is 1.31 to 1.34 times faster at `-O3`, 1.14 to 1.16 times at `-O2`
and 1.32 to 1.35 times with the tables in RAM; `QRFFT1D` 1.19 to 1.25, 1.10 to 1.13 and 1.20 to 1.25 times.
Issue #384 came from an application whose `QFFT1D<256>` (with a short windowing step) took 109,627 cycles
at tinymind v18.4 and 131,659 from v18.5, when #284 moved the stage out of line. This bench never showed that
step (its v18.4 build, with the loop inlined into a different caller, took 165,570 cycles at `-O3`), which is
the register-allocation sensitivity #284 describes; with the fix the same transform takes 92,668 here.

## What changed in #285

`FFT1D` had the same loop structure as `QFFT1D` before #284, and on the F411 at `-O3` its cost per butterfly
varied with N in the same way: 104, 81 and 99 cycles at N = 64, 128 and 256. Its stages are now
`detail::fftButterflyStage`, out of line, with the same three values across the inner loop; each butterfly's
arithmetic is written exactly as before. The outputs are unchanged: for Q8.8 (round-up and truncating),
Q16.16, float and double, forward and inverse, at N = 2 to 1,024, the new code matches the old bit for bit
on the host at `-O2` and at `-O3 -march=x86-64-v3`, and the board hashes equal the host's. Against the
earlier results, `FFT1D<Q8.8>` is 1.08 to 1.36 times faster on the F411 at `-O3`, 1.03 to 1.06 times at
`-O2`, 1.15 to 1.23 times on the L031 at `-O3` and 1.06 to 1.07 times at `-O2`.

## Reproduce

With `arm-none-eabi-gcc`, `openocd`, a host `g++`, and the board attached (probe serials in
`../framework_comparison_f411/local.mk`, as `STLINK_f411=`, `STLINK_l031=` and `STLINK_h753=`, or `STLINK=<serial>`):

```
make LEVEL=O3 run                  # F411 -> results/raw_f411_O3.txt
make LEVEL=O2 run
make BOARD=l031 LEVEL=O3 run       # L031 -> results/raw_l031_O3.txt
make BOARD=l031 LEVEL=O2 run
make TW=ram LEVEL=O3 run           # -> results/raw_f411_O3_twram.txt
make BOARD=l031 TW=ram LEVEL=O3 run
make IMG=fft1d LEVEL=O3 run        # -> results/raw_fft1d_f411_O3.txt
make IMG=fft1d BOARD=l031 LEVEL=O2 run
make BOARD=h753 LEVEL=O3 run       # H753 -> results/raw_h753_O3.txt (also TW=ram, IMG=fft1d)
```

`make` alone builds the image without flashing it. A changed tinymind header rebuilds the image and the
host-side hashes, so a run never re-measures a stale binary. `EXTRA=<flags>` adds compiler flags to the board
image.
