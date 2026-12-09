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

#include "include/tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

/*
 * The audio front end of TensorFlow Lite Micro's micro_speech example, in
 * integer arithmetic that gives the same bits as TFLite Micro's signal
 * library. One frame of int16 samples becomes one row of features:
 *
 *   1. window          w[n] = (x[n] * window[n]) >> shift, saturated to int16
 *   2. auto scale      shift the frame left by s bits so its largest |sample|
 *                      reaches bit 14 (TFLM's FftAutoScale)
 *   3. real FFT        16-bit fixed-point FFT with kissfft's rounding: every
 *                      radix-4 and radix-2 stage scales by 1/4 or 1/2 and
 *                      rounds, as TFLM's RFFT kernel does
 *   4. energy          |X[k]|^2 for start <= k < end, 0 elsewhere
 *   5. filter bank     triangular mel channels with Q12 weights and
 *                      unweights, summed in 64 bits
 *   6. square root     rounded integer square root, shifted right by s
 *   7. noise estimate  a per-channel smoothed noise floor (even and odd
 *                      channels smoothed differently) is subtracted, keeping
 *                      at least a fraction of the signal; it persists from
 *                      frame to frame until reset()
 *   8. PCAN            per-channel automatic gain control from the noise
 *                      estimate through a piecewise-quadratic gain table
 *   9. log             natural log from a 129-entry log2 table, scaled
 *  10. int8 output     y = (v * mul + add) / div + offset, clamped, the
 *                      quantization micro_speech's model expects
 *
 * Every table (window, filter bank, PCAN gain table, FFT twiddles) comes
 * from TFLite Micro's audio preprocessor model: apps/import_tflite's
 * tinymind_import_frontend.py reads them out of it and writes a config
 * header. The output equals TFLite Micro's for every frame, the noise
 * estimate's state included.
 *
 * Integer only, no allocation, freestanding-safe. QMicroFrontend holds its
 * work buffers and state: for a 512-point FFT and 40 channels, about 5 KB.
 */

namespace tinymind {

    namespace qmicrofrontend_detail {

        // Position of the most significant set bit, counting from 1, and 32
        // for 0: TFLite Micro's MostSignificantBit32 as GCC builds it.
        inline uint32_t msb32(uint32_t x)
        {
            if (x == 0u)
            {
                return 32u;
            }
            uint32_t n = 0u;
            while (x != 0u)
            {
                x >>= 1u;
                ++n;
            }
            return n;
        }

        inline uint32_t msb64(uint64_t x)
        {
            if (x == 0u)
            {
                return 64u;
            }
            uint32_t n = 0u;
            while (x != 0u)
            {
                x >>= 1u;
                ++n;
            }
            return n;
        }

        // An int32 value stored into an int16, keeping the low 16 bits as C
        // and C++ compilers do.
        inline int16_t wrap16(int32_t v)
        {
            const uint32_t u = static_cast<uint32_t>(v) & 0xFFFFu;
            return (u >= 0x8000u) ? static_cast<int16_t>(static_cast<int32_t>(u) - 65536) : static_cast<int16_t>(u);
        }

        // round(65536 * (log2(1 + i / 128) - i / 128)), i = 0..128, and a
        // trailing 0: TFLite Micro's kLogLut.
        static const uint16_t logTable[130] = {
            0,    224,  442,  654,  861,  1063, 1259, 1450, 1636, 1817, 1992, 2163,
            2329, 2490, 2646, 2797, 2944, 3087, 3224, 3358, 3487, 3611, 3732, 3848,
            3960, 4068, 4172, 4272, 4368, 4460, 4549, 4633, 4714, 4791, 4864, 4934,
            5001, 5063, 5123, 5178, 5231, 5280, 5326, 5368, 5408, 5444, 5477, 5507,
            5533, 5557, 5578, 5595, 5610, 5622, 5631, 5637, 5640, 5641, 5638, 5633,
            5626, 5615, 5602, 5586, 5568, 5547, 5524, 5498, 5470, 5439, 5406, 5370,
            5332, 5291, 5249, 5203, 5156, 5106, 5054, 5000, 4944, 4885, 4825, 4762,
            4697, 4630, 4561, 4490, 4416, 4341, 4264, 4184, 4103, 4020, 3935, 3848,
            3759, 3668, 3575, 3481, 3384, 3286, 3186, 3084, 2981, 2875, 2768, 2659,
            2549, 2437, 2323, 2207, 2090, 1971, 1851, 1729, 1605, 1480, 1353, 1224,
            1094, 963,  830,  695,  559,  421,  282,  142,  0,    0};

        // kissfft's fixed-point helpers for 16-bit samples (FRACBITS 15).
        inline int16_t sround(int32_t x)
        {
            return wrap16(static_cast<int32_t>(static_cast<uint32_t>(x) + 16384u) >> 15);
        }

        inline int16_t fixdiv(int16_t x, int32_t radix)
        {
            return sround(static_cast<int32_t>(x) * (32767 / radix));
        }

        struct Complex16
        {
            int16_t r;
            int16_t i;
        };

        inline Complex16 cmul(Complex16 a, const int16_t* b)
        {
            Complex16 m;
            m.r = sround(static_cast<int32_t>(a.r) * b[0] - static_cast<int32_t>(a.i) * b[1]);
            m.i = sround(static_cast<int32_t>(a.r) * b[1] + static_cast<int32_t>(a.i) * b[0]);
            return m;
        }

        inline Complex16 cadd(Complex16 a, Complex16 b)
        {
            Complex16 c;
            c.r = wrap16(static_cast<int32_t>(a.r) + b.r);
            c.i = wrap16(static_cast<int32_t>(a.i) + b.i);
            return c;
        }

        inline Complex16 csub(Complex16 a, Complex16 b)
        {
            Complex16 c;
            c.r = wrap16(static_cast<int32_t>(a.r) - b.r);
            c.i = wrap16(static_cast<int32_t>(a.i) - b.i);
            return c;
        }

    } // namespace qmicrofrontend_detail

    /**
     * TFLite Micro's ApplyWindow: (x * window) >> shift, saturated to int16.
     */
    inline void qSignalWindow(const int16_t* input, const int16_t* window, std::size_t size, int shift,
                              int16_t* output)
    {
        for (std::size_t i = 0; i < size; ++i)
        {
            const int32_t raw = (static_cast<int32_t>(input[i]) * window[i]) >> shift;
            output[i] = (raw < -32768) ? static_cast<int16_t>(-32768)
                      : (raw > 32767) ? static_cast<int16_t>(32767)
                      : static_cast<int16_t>(raw);
        }
    }

    /**
     * TFLite Micro's FftAutoScale: shifts the frame left so its largest
     * magnitude reaches bit 14 and returns the shift. The search for the
     * largest magnitude is TFLM's, including its handling of -32768 (stored
     * back into an int16, it wraps to -32768, and every later sample then
     * compares greater).
     */
    inline int qSignalFftAutoScale(const int16_t* input, std::size_t size, int16_t* output)
    {
        int16_t largest = 0;
        for (std::size_t i = 0; i < size; ++i)
        {
            const int16_t value = input[i];
            if (value > largest)
            {
                largest = value;
            }
            else if (-static_cast<int32_t>(value) > largest)
            {
                largest = qmicrofrontend_detail::wrap16(-static_cast<int32_t>(value));
            }
        }
        const uint32_t bits = qmicrofrontend_detail::msb32(static_cast<uint32_t>(static_cast<int32_t>(largest)));
        int scaleBits = 16 - static_cast<int>(bits) - 1;
        if (scaleBits <= 0)
        {
            scaleBits = 0;
        }
        for (std::size_t i = 0; i < size; ++i)
        {
            output[i] = qmicrofrontend_detail::wrap16(static_cast<int32_t>(input[i]) * (1 << scaleBits));
        }
        return scaleBits;
    }

    /**
     * The real FFT of TFLite Micro's int16 RFFT kernel: kissfft's kiss_fftr
     * built with FIXED_POINT=16, a FftLength / 2 point complex FFT of radix-4
     * stages (and one radix-2 stage when log2(FftLength / 2) is odd) followed
     * by the real-split step. Every butterfly scales its inputs by 1 / radix
     * and rounds, so the output is the DFT divided by FftLength.
     *
     * twiddles holds FftLength / 2 complex values (real, imaginary
     * interleaved), floor(0.5 + 32767 * cos / sin(-2 pi i / (FftLength / 2)));
     * superTwiddles FftLength / 4 values at phase -pi ((i + 1) / (FftLength / 2)
     * + 0.5). buildQSignalRfftTwiddles computes both on a host.
     */
    template<std::size_t FftLength>
    struct QSignalRfft16
    {
        static_assert(FftLength >= 4u && (FftLength & (FftLength - 1u)) == 0u,
                      "QSignalRfft16: FftLength must be a power of two, at least 4");

        static constexpr std::size_t Half = FftLength / 2u;
        static constexpr std::size_t OutputSize = 2u * (Half + 1u);  // int16 values, real and imaginary interleaved
        static constexpr std::size_t ScratchSize = Half;            // ScratchType values
        typedef qmicrofrontend_detail::Complex16 ScratchType;      // one complex int16 value

        const int16_t* twiddles;
        const int16_t* superTwiddles;

        /**
         * input: FftLength int16 samples. output: Half + 1 complex values
         * (OutputSize int16). scratch: ScratchSize complex values.
         */
        void apply(const int16_t* input, int16_t* output, ScratchType* scratch) const
        {
            using namespace qmicrofrontend_detail;
            Complex16* const buffer = scratch;

            // Stage radices, outermost first: kissfft's kf_factor takes out
            // fours, then a two.
            std::size_t radix[32];
            std::size_t stages = 0;
            std::size_t n = Half;
            while (n > 1u)
            {
                const std::size_t p = ((n % 4u) == 0u) ? 4u : 2u;
                radix[stages++] = p;
                n /= p;
            }

            // kissfft's recursion reads the input at a mixed-radix digit
            // reversal of each output position; the butterflies of a stage
            // only combine values within a block, so the stages can run
            // innermost first over the whole buffer.
            for (std::size_t pos = 0; pos < Half; ++pos)
            {
                std::size_t rem = pos;
                std::size_t span = Half;
                std::size_t stride = 1u;
                std::size_t source = 0;
                for (std::size_t s = 0; s < stages; ++s)
                {
                    span /= radix[s];
                    source += (rem / span) * stride;
                    rem %= span;
                    stride *= radix[s];
                }
                buffer[pos].r = input[2u * source];
                buffer[pos].i = input[2u * source + 1u];
            }

            for (std::size_t s = stages; s-- > 0u;)
            {
                std::size_t fstride = 1u;
                for (std::size_t t = 0; t < s; ++t)
                {
                    fstride *= radix[t];
                }
                const std::size_t p = radix[s];
                const std::size_t m = Half / (fstride * p);
                for (std::size_t block = 0; block < Half; block += p * m)
                {
                    if (p == 4u)
                    {
                        butterfly4(buffer + block, fstride, m);
                    }
                    else
                    {
                        butterfly2(buffer + block, fstride, m);
                    }
                }
            }

            // Real split (kiss_fftr).
            Complex16 tdc = buffer[0];
            tdc.r = fixdiv(tdc.r, 2);
            tdc.i = fixdiv(tdc.i, 2);
            output[0] = wrap16(static_cast<int32_t>(tdc.r) + tdc.i);
            output[1] = 0;
            output[2u * Half] = wrap16(static_cast<int32_t>(tdc.r) - tdc.i);
            output[2u * Half + 1u] = 0;
            for (std::size_t k = 1; k <= Half / 2u; ++k)
            {
                Complex16 fpk = buffer[k];
                Complex16 fpnk;
                fpnk.r = buffer[Half - k].r;
                fpnk.i = wrap16(-static_cast<int32_t>(buffer[Half - k].i));
                fpk.r = fixdiv(fpk.r, 2);
                fpk.i = fixdiv(fpk.i, 2);
                fpnk.r = fixdiv(fpnk.r, 2);
                fpnk.i = fixdiv(fpnk.i, 2);
                const Complex16 f1k = cadd(fpk, fpnk);
                const Complex16 f2k = csub(fpk, fpnk);
                const Complex16 tw = cmul(f2k, superTwiddles + 2u * (k - 1u));
                output[2u * k] = static_cast<int16_t>((static_cast<int32_t>(f1k.r) + tw.r) >> 1);
                output[2u * k + 1u] = static_cast<int16_t>((static_cast<int32_t>(f1k.i) + tw.i) >> 1);
                output[2u * (Half - k)] = static_cast<int16_t>((static_cast<int32_t>(f1k.r) - tw.r) >> 1);
                output[2u * (Half - k) + 1u] = static_cast<int16_t>((static_cast<int32_t>(tw.i) - f1k.i) >> 1);
            }
        }

    private:
        void butterfly2(qmicrofrontend_detail::Complex16* out, std::size_t fstride, std::size_t m) const
        {
            using namespace qmicrofrontend_detail;
            for (std::size_t k = 0; k < m; ++k)
            {
                Complex16& a = out[k];
                Complex16& b = out[k + m];
                a.r = fixdiv(a.r, 2);
                a.i = fixdiv(a.i, 2);
                b.r = fixdiv(b.r, 2);
                b.i = fixdiv(b.i, 2);
                const Complex16 t = cmul(b, twiddles + 2u * (k * fstride));
                b = csub(a, t);
                a = cadd(a, t);
            }
        }

        void butterfly4(qmicrofrontend_detail::Complex16* out, std::size_t fstride, std::size_t m) const
        {
            using namespace qmicrofrontend_detail;
            for (std::size_t k = 0; k < m; ++k)
            {
                Complex16& f0 = out[k];
                Complex16& f1 = out[k + m];
                Complex16& f2 = out[k + 2u * m];
                Complex16& f3 = out[k + 3u * m];
                f0.r = fixdiv(f0.r, 4);
                f0.i = fixdiv(f0.i, 4);
                f1.r = fixdiv(f1.r, 4);
                f1.i = fixdiv(f1.i, 4);
                f2.r = fixdiv(f2.r, 4);
                f2.i = fixdiv(f2.i, 4);
                f3.r = fixdiv(f3.r, 4);
                f3.i = fixdiv(f3.i, 4);
                const Complex16 s0 = cmul(f1, twiddles + 2u * (k * fstride));
                const Complex16 s1 = cmul(f2, twiddles + 2u * (k * fstride * 2u));
                const Complex16 s2 = cmul(f3, twiddles + 2u * (k * fstride * 3u));
                const Complex16 s5 = csub(f0, s1);
                f0 = cadd(f0, s1);
                const Complex16 s3 = cadd(s0, s2);
                const Complex16 s4 = csub(s0, s2);
                f2 = csub(f0, s3);
                f0 = cadd(f0, s3);
                f1.r = wrap16(static_cast<int32_t>(s5.r) + s4.i);
                f1.i = wrap16(static_cast<int32_t>(s5.i) - s4.r);
                f3.r = wrap16(static_cast<int32_t>(s5.r) - s4.i);
                f3.i = wrap16(static_cast<int32_t>(s5.i) + s4.r);
            }
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<std::size_t FftLength> constexpr std::size_t QSignalRfft16<FftLength>::Half;
    template<std::size_t FftLength> constexpr std::size_t QSignalRfft16<FftLength>::OutputSize;
    template<std::size_t FftLength> constexpr std::size_t QSignalRfft16<FftLength>::ScratchSize;
#endif

    /**
     * TFLite Micro's SpectrumToEnergy: real^2 + imaginary^2 for
     * start <= k < end. Entries outside the range are left untouched, as in
     * TFLM; QMicroFrontend sets them to 0.
     */
    inline void qSignalEnergy(const int16_t* spectrum, std::size_t start, std::size_t end, uint32_t* output)
    {
        for (std::size_t k = start; k < end; ++k)
        {
            const int32_t re = spectrum[2u * k];
            const int32_t im = spectrum[2u * k + 1u];
            output[k] = static_cast<uint32_t>(re * re) + static_cast<uint32_t>(im * im);
        }
    }

    /**
     * The mel filter bank of TFLite Micro's FilterbankAccumulateChannels.
     * Each of the numChannels + 1 entries of frequencyStarts, weightStarts
     * and widths describes one run of spectrum bins; a bin's energy times
     * its weight goes to that channel and times its unweight to the next.
     * Entry 0 only collects the unweights of channel 0.
     */
    struct QSignalFilterBank
    {
        std::size_t numChannels;
        const int16_t* weights;
        const int16_t* unweights;
        const int16_t* frequencyStarts;
        const int16_t* weightStarts;
        const int16_t* widths;

        /** output: numChannels values (TFLM's work area without entry 0). */
        void apply(const uint32_t* energy, uint64_t* output) const
        {
            uint64_t weighted = 0;
            uint64_t unweighted = 0;
            for (std::size_t c = 0; c <= numChannels; ++c)
            {
                const int32_t start = frequencyStarts[c];
                const int32_t weightStart = weightStarts[c];
                for (int32_t j = 0; j < widths[c]; ++j)
                {
                    const uint64_t e = energy[start + j];
                    weighted += static_cast<uint64_t>(static_cast<int64_t>(weights[weightStart + j])) * e;
                    unweighted += static_cast<uint64_t>(static_cast<int64_t>(unweights[weightStart + j])) * e;
                }
                if (c > 0u)
                {
                    output[c - 1u] = weighted;
                }
                weighted = unweighted;
                unweighted = 0;
            }
        }
    };

    /** TFLite Micro's Sqrt32: the integer square root, rounded. */
    inline uint16_t qSignalSqrt32(uint32_t num)
    {
        if (num == 0u)
        {
            return 0u;
        }
        uint32_t res = 0;
        int maxBit = 32 - static_cast<int>(qmicrofrontend_detail::msb32(num));
        maxBit |= 1;
        uint32_t bit = 1u << (31 - maxBit);
        int iterations = (31 - maxBit) / 2 + 1;
        while (iterations-- > 0)
        {
            if (num >= res + bit)
            {
                num -= res + bit;
                res = (res >> 1u) + bit;
            }
            else
            {
                res >>= 1u;
            }
            bit >>= 2u;
        }
        if ((num > res) && (res != 0xFFFFu))
        {
            ++res;
        }
        return static_cast<uint16_t>(res);
    }

    /**
     * TFLite Micro's Sqrt64. Below 2^32 it takes Sqrt32, which is off by
     * one near 2^32 (its result saturates at 0xFFFF); TFLM accepts that, and
     * so does this.
     */
    inline uint32_t qSignalSqrt64(uint64_t num)
    {
        if ((num >> 32u) == 0u)
        {
            return qSignalSqrt32(static_cast<uint32_t>(num));
        }
        uint64_t res = 0;
        int maxBit = 64 - static_cast<int>(qmicrofrontend_detail::msb64(num));
        maxBit |= 1;
        uint64_t bit = static_cast<uint64_t>(1u) << (63 - maxBit);
        int iterations = (63 - maxBit) / 2 + 1;
        while (iterations-- > 0)
        {
            if (num >= res + bit)
            {
                num -= res + bit;
                res = (res >> 1u) + bit;
            }
            else
            {
                res >>= 1u;
            }
            bit >>= 2u;
        }
        if ((num > res) && (res != 0xFFFFFFFFu))
        {
            ++res;
        }
        return static_cast<uint32_t>(res);
    }

    /**
     * TFLite Micro's FilterbankSpectralSubtraction parameters. smoothing
     * and its complement are fractions in Q(spectralSubtractionBits); the
     * alternate pair applies to odd channels.
     */
    struct QSignalNoiseReductionParams
    {
        uint32_t smoothing;
        uint32_t oneMinusSmoothing;
        uint32_t alternateSmoothing;
        uint32_t alternateOneMinusSmoothing;
        uint32_t minSignalRemaining;
        int smoothingBits;
        int spectralSubtractionBits;
        bool clamping;
    };

    /**
     * One frame of spectral subtraction: updates noiseEstimate (numChannels
     * values, the state carried from frame to frame) and writes the
     * noise-reduced channels.
     */
    inline void qSignalSpectralSubtraction(const QSignalNoiseReductionParams& p, std::size_t numChannels,
                                           const uint32_t* input, uint32_t* output, uint32_t* noiseEstimate)
    {
        for (std::size_t i = 0; i < numChannels; ++i)
        {
            const bool odd = (i & 1u) != 0u;
            const uint32_t smoothing = odd ? p.alternateSmoothing : p.smoothing;
            const uint32_t oneMinus = odd ? p.alternateOneMinusSmoothing : p.oneMinusSmoothing;
            const uint32_t scaled = input[i] << p.smoothingBits;
            noiseEstimate[i] = static_cast<uint32_t>(
                (static_cast<uint64_t>(scaled) * smoothing + static_cast<uint64_t>(noiseEstimate[i]) * oneMinus) >>
                p.spectralSubtractionBits);
            uint32_t estimate = noiseEstimate[i];
            if (estimate > scaled)
            {
                estimate = scaled;
                if (p.clamping)
                {
                    noiseEstimate[i] = estimate;
                }
            }
            const uint32_t floor = static_cast<uint32_t>(
                (static_cast<uint64_t>(input[i]) * p.minSignalRemaining) >> p.spectralSubtractionBits);
            const uint32_t subtracted = (scaled - estimate) >> p.smoothingBits;
            output[i] = (subtracted > floor) ? subtracted : floor;
        }
    }

    /**
     * TFLite Micro's WideDynamicFunction: the PCAN gain for a noise level,
     * from a table of three coefficients per octave (gainTable has
     * 3 + 4 * 30 + 2 entries for 32-bit levels; the importer copies it out
     * of the model).
     */
    inline int16_t qSignalPcanGain(uint32_t x, const int16_t* gainTable)
    {
        if (x <= 2u)
        {
            return gainTable[x];
        }
        const int32_t interval = static_cast<int32_t>(qmicrofrontend_detail::msb32(x));
        const int16_t* lut = gainTable + (4 * interval - 6);
        const uint32_t shifted = (interval < 11) ? (x << (11 - interval)) : (x >> (interval - 11));
        const int32_t frac = static_cast<int32_t>(shifted & 0x3FFu);
        uint32_t result = static_cast<uint32_t>((static_cast<int32_t>(lut[2]) * frac) >> 5);
        result += static_cast<uint32_t>(static_cast<int32_t>(lut[1])) << 5u;
        result *= static_cast<uint32_t>(frac);
        int32_t value = static_cast<int32_t>(result + (1u << 14u)) >> 15;
        value += lut[0];
        return qmicrofrontend_detail::wrap16(value);
    }

    /** TFLite Micro's PcanShrink (12 SNR bits, 6 output bits). */
    inline uint32_t qSignalPcanShrink(uint32_t x)
    {
        if (x < (2u << 12u))
        {
            return (x * x) >> (2u + 2u * 12u - 6u);
        }
        return (x >> (12u - 6u)) - (1u << 6u);
    }

    /** One frame of PCAN, in place on channels. */
    inline void qSignalPcan(const int16_t* gainTable, int snrShift, const uint32_t* noiseEstimate,
                            uint32_t* channels, std::size_t numChannels)
    {
        for (std::size_t i = 0; i < numChannels; ++i)
        {
            const uint32_t gain =
                static_cast<uint32_t>(static_cast<int32_t>(qSignalPcanGain(noiseEstimate[i], gainTable)));
            const uint32_t snr = static_cast<uint32_t>((static_cast<uint64_t>(channels[i]) * gain) >> snrShift);
            channels[i] = qSignalPcanShrink(snr);
        }
    }

    /** TFLite Micro's Log32: ln(x) * outScale / 65536, rounded, for x > 0. */
    inline uint32_t qSignalLog32(uint32_t x, uint32_t outScale)
    {
        using qmicrofrontend_detail::logTable;
        const uint32_t integer = qmicrofrontend_detail::msb32(x) - 1u;
        int32_t frac = static_cast<int32_t>(static_cast<int64_t>(x) - (static_cast<int64_t>(1) << integer));
        if (integer < 16u)
        {
            frac = static_cast<int32_t>(static_cast<uint32_t>(frac) << (16u - integer));
        }
        else
        {
            frac >>= (integer - 16u);
        }
        const uint32_t baseSeg = static_cast<uint32_t>(frac) >> 9u;
        const int32_t c0 = logTable[baseSeg];
        const int32_t c1 = logTable[baseSeg + 1u];
        const int32_t segBase = static_cast<int32_t>(512u * baseSeg);
        const int32_t relPos = ((c1 - c0) * (frac - segBase)) >> 16;
        const uint32_t fraction = static_cast<uint32_t>(frac + c0 + relPos);
        const uint32_t log2 = (integer << 16u) + fraction;
        const uint32_t loge = static_cast<uint32_t>((static_cast<uint64_t>(45426u) * log2 + 32768u) >> 16u);
        return (outScale * loge + 32768u) >> 16u;
    }

    /** TFLite Micro's FilterbankLog: int16 log features. */
    inline void qSignalFilterBankLog(const uint32_t* input, std::size_t numChannels, uint32_t outputScale,
                                     int correctionBits, int16_t* output)
    {
        for (std::size_t i = 0; i < numChannels; ++i)
        {
            const uint32_t scaled = input[i] << correctionBits;
            if (scaled > 1u)
            {
                const uint32_t v = qSignalLog32(scaled, outputScale);
                output[i] = static_cast<int16_t>((v < 32767u) ? v : 32767u);
            }
            else
            {
                output[i] = 0;
            }
        }
    }

    /**
     * The integer mapping from log features to the model's int8 input:
     * (v * mul + add) / div truncated toward zero, plus offset, clamped to
     * [low, high]. micro_speech's preprocessor uses 256, 333, 666, -128,
     * -128 and 127.
     */
    struct QSignalInt8Output
    {
        int32_t mul;
        int32_t add;
        int32_t div;
        int32_t offset;
        int32_t low;
        int32_t high;

        int8_t apply(int16_t v) const
        {
            int32_t y = (static_cast<int32_t>(v) * mul + add) / div + offset;
            y = (y < low) ? low : y;
            y = (y > high) ? high : y;
            return static_cast<int8_t>(y);
        }
    };

    /**
     * Everything QMicroFrontend needs, as tinymind_import_frontend.py
     * writes it from a TFLite Micro audio preprocessor model.
     */
    struct QMicroFrontendConfig
    {
        const int16_t* window;              // WindowSize Q(windowShift) weights
        int windowShift;
        const int16_t* twiddles;            // QSignalRfft16 tables
        const int16_t* superTwiddles;
        std::size_t energyStart;            // spectrum bins kept: [energyStart, energyEnd)
        std::size_t energyEnd;
        QSignalFilterBank filterBank;
        QSignalNoiseReductionParams noiseReduction;
        const int16_t* pcanGainTable;
        int pcanSnrShift;
        int logCorrectionBits;
        uint32_t logOutputScale;
        QSignalInt8Output output;
    };

    /**
     * The whole front end, one frame per call. Holds the noise estimate
     * (reset() clears it, as TFLite Micro's interpreter reset does) and its
     * work buffers.
     */
    template<std::size_t WindowSize, std::size_t FftLength, std::size_t Channels>
    class QMicroFrontend
    {
    public:
        static_assert(WindowSize <= FftLength, "QMicroFrontend: the window must fit in the FFT");

        typedef QSignalRfft16<FftLength> FftType;
        static constexpr std::size_t Bins = FftLength / 2u + 1u;

        QMicroFrontend()
            : config(0), samples(), spectrum(), scratch(), energy(), accumulated(), magnitude(), reduced(),
              noiseEstimate()
        {
        }

        void init(const QMicroFrontendConfig& c)
        {
            config = &c;
            reset();
        }

        void reset()
        {
            for (std::size_t i = 0; i < Channels; ++i)
            {
                noiseEstimate[i] = 0;
            }
        }

        /** One frame of WindowSize samples to Channels int16 log features. */
        void processLog(const int16_t* frame, int16_t* logFeatures)
        {
            const QMicroFrontendConfig& c = *config;
            qSignalWindow(frame, c.window, WindowSize, c.windowShift, samples);
            for (std::size_t i = WindowSize; i < FftLength; ++i)
            {
                samples[i] = 0;
            }
            const int scaleBits = qSignalFftAutoScale(samples, WindowSize, samples);
            FftType fft;
            fft.twiddles = c.twiddles;
            fft.superTwiddles = c.superTwiddles;
            fft.apply(samples, spectrum, scratch);
            for (std::size_t k = 0; k < Bins; ++k)
            {
                energy[k] = 0;
            }
            qSignalEnergy(spectrum, c.energyStart, c.energyEnd, energy);
            c.filterBank.apply(energy, accumulated);
            for (std::size_t i = 0; i < Channels; ++i)
            {
                magnitude[i] = qSignalSqrt64(accumulated[i]) >> scaleBits;
            }
            qSignalSpectralSubtraction(c.noiseReduction, Channels, magnitude, reduced, noiseEstimate);
            qSignalPcan(c.pcanGainTable, c.pcanSnrShift, noiseEstimate, reduced, Channels);
            qSignalFilterBankLog(reduced, Channels, c.logOutputScale, c.logCorrectionBits, logFeatures);
        }

        /** One frame to Channels int8 features, the model's input row. */
        void process(const int16_t* frame, int8_t* features)
        {
            int16_t logFeatures[Channels];
            processLog(frame, logFeatures);
            for (std::size_t i = 0; i < Channels; ++i)
            {
                features[i] = config->output.apply(logFeatures[i]);
            }
        }

        const uint32_t* noise() const
        {
            return noiseEstimate;
        }

    private:
        const QMicroFrontendConfig* config;
        int16_t samples[FftLength];
        int16_t spectrum[FftType::OutputSize];
        typename FftType::ScratchType scratch[FftType::ScratchSize];
        uint32_t energy[Bins];
        uint64_t accumulated[Channels];
        uint32_t magnitude[Channels];
        uint32_t reduced[Channels];
        uint32_t noiseEstimate[Channels];
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<std::size_t WindowSize, std::size_t FftLength, std::size_t Channels>
    constexpr std::size_t QMicroFrontend<WindowSize, FftLength, Channels>::Bins;
#endif

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>

namespace tinymind {

    /**
     * Host builder for QSignalRfft16's tables, kissfft's kf_cexp with
     * FIXED_POINT=16: floor(0.5 + 32767 * cos(phase)) and the same for sin.
     * twiddles: FftLength int16 (FftLength / 2 complex values);
     * superTwiddles: FftLength / 2 int16 (FftLength / 4 complex values).
     */
    inline void buildQSignalRfftTwiddles(std::size_t fftLength, int16_t* twiddles, int16_t* superTwiddles)
    {
        const double pi = 3.14159265358979323846264338327;
        const std::size_t half = fftLength / 2u;
        for (std::size_t i = 0; i < half; ++i)
        {
            const double phase = -2.0 * pi * static_cast<double>(i) / static_cast<double>(half);
            twiddles[2u * i] = static_cast<int16_t>(std::floor(0.5 + 32767.0 * std::cos(phase)));
            twiddles[2u * i + 1u] = static_cast<int16_t>(std::floor(0.5 + 32767.0 * std::sin(phase)));
        }
        for (std::size_t i = 0; i < half / 2u; ++i)
        {
            const double phase = -pi * (static_cast<double>(i + 1u) / static_cast<double>(half) + 0.5);
            superTwiddles[2u * i] = static_cast<int16_t>(std::floor(0.5 + 32767.0 * std::cos(phase)));
            superTwiddles[2u * i + 1u] = static_cast<int16_t>(std::floor(0.5 + 32767.0 * std::sin(phase)));
        }
    }

} // namespace tinymind
#endif
