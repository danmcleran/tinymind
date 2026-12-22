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

// Tests for average pools over windows whose sum is near or past 32 bits
// (detail::PoolSum in cpp/qpool2d.hpp). Included by quantization_unit_test.cpp
// inside its test suite, after <vector>. The pools that must not compile are in
// unit_test/embedded/qpool_static_regressions.cpp.

namespace qpool_wide_sum_test
{
    template<typename Storage, typename Accum, uint64_t Taps, bool Holds, bool Divides32>
    struct Limit
    {
        typedef tinymind::detail::PoolSum<Storage, Accum, Taps> Sum;
        static_assert(Sum::AccumHoldsSum == Holds, "accumulator limit");
        static_assert(tinymind::is_same<typename Sum::DivideType, int32_t>::value == Divides32, "divide limit");
        static constexpr bool checked = true;
    };

    // The last size that divides in 32 bits, the last an int32_t sums, and the first it does not.
    static_assert(Limit<int16_t, int32_t, 65535, true, true>::checked, "");
    static_assert(Limit<int16_t, int32_t, 65536, true, false>::checked, "");
    static_assert(Limit<int16_t, int32_t, 65537, false, false>::checked, "");
    static_assert(Limit<int8_t, int32_t, 16711935, true, true>::checked, "");
    static_assert(Limit<int8_t, int32_t, 16711936, true, false>::checked, "");
    static_assert(Limit<int8_t, int32_t, 16777216, true, false>::checked, "");
    static_assert(Limit<int8_t, int32_t, 16777217, false, false>::checked, "");
    // A wider accumulator lifts the first limit, and leaves a small pool's division in 32 bits.
    static_assert(Limit<int16_t, int64_t, 65537, true, false>::checked, "");
    static_assert(Limit<int16_t, int64_t, 4, true, true>::checked, "");
    // A narrower one lowers it.
    static_assert(Limit<int8_t, int16_t, 256, true, true>::checked, "");
    static_assert(Limit<int8_t, int16_t, 257, false, true>::checked, "");
    // Unsigned storage, and an unsigned accumulator, which cannot hold a negative sum.
    static_assert(Limit<uint8_t, int32_t, 8421504, true, false>::checked, "");
    static_assert(Limit<uint8_t, int32_t, 8421505, false, false>::checked, "");
    static_assert(Limit<uint8_t, uint32_t, 16843009, true, false>::checked, "");
    static_assert(Limit<uint8_t, uint32_t, 16843010, false, false>::checked, "");
    static_assert(Limit<int8_t, uint32_t, 1, false, true>::checked, "");

    // Values alternating between v and v + step, whose mean must be want.
    template<typename Pool>
    void expectAll(const int v, const int step, const int want)
    {
        typedef typename Pool::StorageType Storage;
        const std::size_t inputSize = Pool::InputSize;
        const std::size_t outputSize = Pool::OutputSize;
        std::vector<Storage> in(inputSize);
        for (std::size_t i = 0; i < inputSize; ++i)
        {
            in[i] = static_cast<Storage>(v + ((i % 2u) ? step : 0));
        }
        std::vector<Storage> out(outputSize, 0);
        const Pool pool = {static_cast<Storage>(-(1 << (8 * sizeof(Storage) - 1))),
                           static_cast<Storage>((1 << (8 * sizeof(Storage) - 1)) - 1)};
        pool.forward(in.data(), out.data());
        for (std::size_t o = 0; o < outputSize; ++o)
        {
            BOOST_TEST(static_cast<int>(out[o]) == want, "H*W " << inputSize << " output " << o << ": " << out[o]);
        }
    }

    // The global pool, the windowed one, and a padded one whose windows hold
    // H - 1 rows and then all H.
    template<typename Storage, typename Accum, std::size_t H, std::size_t W>
    void check(const int v, const int step, const int want)
    {
        expectAll<tinymind::QGlobalAvgPool2D<Storage, Accum, H, W, 1> >(v, step, want);
        expectAll<tinymind::QAvgPool2D<Storage, Accum, H, W, 1, H, W> >(v, step, want);
        expectAll<tinymind::QAvgPool2D<Storage, Accum, H, W, 1, H, W, 1, 1, 1, 0, 0, 0> >(v, step, want);
    }
}

BOOST_AUTO_TEST_CASE(qavgpool_int32_accumulator_up_to_its_limit)
{
    using qpool_wide_sum_test::check;
    check<int16_t, int32_t, 255, 257>(-32768, 0, -32768);
    check<int16_t, int32_t, 255, 257>(32767, 0, 32767);
    check<int16_t, int32_t, 256, 256>(-32768, 0, -32768);
    check<int16_t, int32_t, 256, 256>(32767, 0, 32767);
    // A mean halfway between two integers rounds away from zero.
    check<int16_t, int32_t, 256, 256>(-32768, 1, -32768);
    check<int16_t, int32_t, 256, 256>(32767, -1, 32767);
    check<int8_t, int32_t, 4096, 4096>(-128, 0, -128);
}

BOOST_AUTO_TEST_CASE(qavgpool_int64_accumulator_past_32_bits)
{
    using qpool_wide_sum_test::check;
    check<int16_t, int64_t, 512, 512>(10000, 0, 10000);
    check<int16_t, int64_t, 512, 512>(-32768, 0, -32768);
    check<int16_t, int64_t, 512, 512>(-32768, 1, -32768);
    check<int8_t, int64_t, 4097, 4096>(-128, 0, -128);
}

BOOST_AUTO_TEST_CASE(qpool_rounded_divide_64_bit)
{
    using tinymind::detail::roundedDivide;
    BOOST_TEST(roundedDivide<int64_t>(7, 0) == 0);
    BOOST_TEST(roundedDivide<int64_t>(5, 2) == 3);
    BOOST_TEST(roundedDivide<int64_t>(-5, 2) == -3);
    BOOST_TEST(roundedDivide<int64_t>(2621440000, 262144) == 10000);
}
