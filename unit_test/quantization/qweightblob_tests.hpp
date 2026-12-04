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

// Tests for cpp/qweightblob.hpp. Included by quantization_unit_test.cpp inside
// its test suite, after <cstring>, <random> and <vector>.

namespace qweightblob_test
{
    // Bit-at-a-time CRC-32 (IEEE, reflected), the definition the table form
    // must equal.
    inline uint32_t referenceCrc32(const uint8_t* data, std::size_t n)
    {
        uint32_t crc = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < n; ++i)
        {
            crc ^= data[i];
            for (int b = 0; b < 8; ++b)
            {
                crc = (crc & 1u) ? (crc >> 1) ^ 0xEDB88320u : (crc >> 1);
            }
        }
        return ~crc;
    }

    inline void putLE32(std::vector<uint8_t>& b, std::size_t at, uint32_t v)
    {
        for (int i = 0; i < 4; ++i)
        {
            b[at + i] = static_cast<uint8_t>(v >> (8 * i));
        }
    }

    // A blob of the given payload, with a valid header.
    inline std::vector<uint8_t> makeBlob(const std::vector<uint8_t>& payload, uint32_t hash, uint32_t version)
    {
        std::vector<uint8_t> b(tinymind::kWeightBlobHeaderSize + payload.size(), 0);
        putLE32(b, 0, tinymind::kWeightBlobMagic);
        b[4] = 1;
        b[6] = 32;
        putLE32(b, 8, hash);
        putLE32(b, 12, static_cast<uint32_t>(payload.size()));
        std::memcpy(b.data() + 32, payload.data(), payload.size());
        putLE32(b, 16, tinymind::crc32(payload.data(), payload.size()));
        putLE32(b, 20, version);
        putLE32(b, 28, tinymind::crc32(b.data(), 28));
        return b;
    }
}

BOOST_AUTO_TEST_CASE(qweightblob_crc32)
{
    const uint8_t check[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    BOOST_TEST(tinymind::crc32(check, 9) == 0xCBF43926u); // the standard check value
    BOOST_TEST(tinymind::crc32(check, 0) == 0u);
    std::mt19937 rng(51);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> data(1000);
    for (uint8_t& v : data)
    {
        v = static_cast<uint8_t>(byte(rng));
    }
    for (std::size_t n = 0; n <= data.size(); n += 37)
    {
        BOOST_TEST(tinymind::crc32(data.data(), n) == qweightblob_test::referenceCrc32(data.data(), n));
        // In two pieces.
        const std::size_t half = n / 3;
        BOOST_TEST(tinymind::crc32Update(tinymind::crc32(data.data(), half), data.data() + half, n - half) ==
                   tinymind::crc32(data.data(), n));
    }
}

BOOST_AUTO_TEST_CASE(qweightblob_readers)
{
    const uint8_t a[4] = {0x78, 0x56, 0x34, 0x12};
    BOOST_TEST(tinymind::readLE32(a) == 0x12345678u);
    BOOST_TEST(tinymind::readLE16(a) == 0x5678u);
    const uint8_t minus1[4] = {0xFF, 0xFF, 0xFF, 0xFF};
    const uint8_t intMin[4] = {0x00, 0x00, 0x00, 0x80};
    const uint8_t intMax[4] = {0xFF, 0xFF, 0xFF, 0x7F};
    BOOST_TEST(tinymind::readLE32Signed(minus1) == -1);
    BOOST_TEST(tinymind::readLE32Signed(intMin) == INT32_MIN);
    BOOST_TEST(tinymind::readLE32Signed(intMax) == INT32_MAX);

    int32_t v = 0;
    BOOST_TEST(tinymind::weight_blob::readInt32(a, 0, INT32_MAX, v));
    BOOST_TEST(v == 0x12345678);
    BOOST_TEST(!tinymind::weight_blob::readInt32(minus1, 0, 10, v));
    int16_t h[2] = {0, 0};
    tinymind::weight_blob::readInt16s(intMin + 2, 1, h);
    BOOST_TEST(h[0] == -32768);
    tinymind::weight_blob::readInt16s(a, 2, h);
    BOOST_TEST(h[0] == 0x5678);
    BOOST_TEST(h[1] == 0x1234);
    tinymind::weight_blob::readInt16s(intMax, 2, h);
    BOOST_TEST(h[0] == -1);
    BOOST_TEST(h[1] == 32767);
    int8_t s = 0;
    BOOST_TEST(tinymind::weight_blob::readInt8(minus1, s));
    BOOST_TEST(s == -1);
    BOOST_TEST(!tinymind::weight_blob::readInt8(a, s));

    const float f = -0.00392156886f;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    uint8_t fb[4];
    for (int i = 0; i < 4; ++i)
    {
        fb[i] = static_cast<uint8_t>(bits >> (8 * i));
    }
    float g = 0.0f;
    tinymind::weight_blob::readFloat(fb, g);
    BOOST_TEST(std::memcmp(&g, &f, 4) == 0);

    // Requantizers: 12 bytes each; the checks.
    uint8_t r[24] = {0};
    const uint8_t good[12] = {0x00, 0x00, 0x00, 0x40, 0x09, 0, 0, 0, 0xF6, 0x80, 0x7F, 0};
    std::memcpy(r, good, 12);
    std::memcpy(r + 12, good, 12);
    tinymind::Requantizer<int32_t, int8_t> rq[2];
    BOOST_TEST(tinymind::weight_blob::readRequantizers(r, 2, rq));
    BOOST_TEST(rq[1].multiplier == (1 << 30));
    BOOST_TEST(rq[1].shift == 9);
    BOOST_TEST(rq[1].zero_point == -10);
    BOOST_TEST(rq[1].qmin == -128);
    BOOST_TEST(rq[1].qmax == 127);
    r[12 + 4] = 32; // shift 32
    BOOST_TEST(!tinymind::weight_blob::readRequantizers(r, 2, rq));
    std::memcpy(r + 12, good, 12);
    r[12 + 4] = 0xE1; r[12 + 5] = 0xFF; r[12 + 6] = 0xFF; r[12 + 7] = 0xFF; // shift -31
    BOOST_TEST(tinymind::weight_blob::readRequantizer(r + 12, rq[0]));
    r[12 + 4] = 0xE0; // shift -32
    BOOST_TEST(!tinymind::weight_blob::readRequantizer(r + 12, rq[0]));
    std::memcpy(r + 12, good, 12);
    r[12 + 3] = 0x80; // multiplier < 0
    BOOST_TEST(!tinymind::weight_blob::readRequantizer(r + 12, rq[0]));
    std::memcpy(r + 12, good, 12);
    r[12 + 9] = 0x10; r[12 + 10] = 0x0F; // qmin 16 > qmax 15
    BOOST_TEST(!tinymind::weight_blob::readRequantizer(r + 12, rq[0]));
}

BOOST_AUTO_TEST_CASE(qweightblob_check)
{
    using tinymind::WeightBlobStatus;
    std::vector<uint8_t> payload(77);
    for (std::size_t i = 0; i < payload.size(); ++i)
    {
        payload[i] = static_cast<uint8_t>(i * 13 + 5);
    }
    const uint32_t hash = 0xA5C3F00Du;
    const std::vector<uint8_t> good = qweightblob_test::makeBlob(payload, hash, 42);
    tinymind::WeightBlobHeader h = {0, 0, 0, 0};
    BOOST_TEST((tinymind::checkWeightBlob(good.data(), good.size(), hash, 77, &h) == WeightBlobStatus::Ok));
    BOOST_TEST(h.model_version == 42u);
    BOOST_TEST(h.payload_size == 77u);
    BOOST_TEST(h.payload_crc == tinymind::crc32(payload.data(), payload.size()));
    // Longer storage than the blob (a flash slot) is fine.
    std::vector<uint8_t> slot(good);
    slot.resize(good.size() + 100, 0xFF);
    BOOST_TEST((tinymind::checkWeightBlob(slot.data(), slot.size(), hash, 77, nullptr) == WeightBlobStatus::Ok));

    BOOST_TEST((tinymind::checkWeightBlob(nullptr, 100, hash, 77, nullptr) == WeightBlobStatus::TooSmall));
    BOOST_TEST((tinymind::checkWeightBlob(good.data(), 31, hash, 77, nullptr) == WeightBlobStatus::TooSmall));
    BOOST_TEST((tinymind::checkWeightBlob(good.data(), good.size() - 1, hash, 77, nullptr) ==
                WeightBlobStatus::TooSmall));
    BOOST_TEST((tinymind::checkWeightBlob(good.data(), good.size(), hash + 1, 77, nullptr) ==
                WeightBlobStatus::LayoutMismatch));
    BOOST_TEST((tinymind::checkWeightBlob(good.data(), good.size(), hash, 76, nullptr) ==
                WeightBlobStatus::BadPayloadSize));
    for (std::size_t i = 0; i < good.size(); ++i)
    {
        // Every single bit flip is caught: in the header by the magic or
        // the header CRC, in the payload by the payload CRC.
        for (int bit = 0; bit < 8; ++bit)
        {
            std::vector<uint8_t> bad(good);
            bad[i] = static_cast<uint8_t>(bad[i] ^ (1u << bit));
            const WeightBlobStatus s = tinymind::checkWeightBlob(bad.data(), bad.size(), hash, 77, nullptr);
            const bool expected = (i < 4) ? (s == WeightBlobStatus::BadMagic)
                : (i < 32) ? (s == WeightBlobStatus::BadHeaderCrc)
                : (s == WeightBlobStatus::BadPayloadCrc);
            BOOST_TEST(expected, "byte " << i << " bit " << bit << ": " << tinymind::weightBlobStatusName(s));
        }
    }
    // A format version this code does not read, with a valid header CRC.
    std::vector<uint8_t> v2(good);
    v2[4] = 2;
    qweightblob_test::putLE32(v2, 28, tinymind::crc32(v2.data(), 28));
    BOOST_TEST((tinymind::checkWeightBlob(v2.data(), v2.size(), hash, 77, nullptr) ==
                WeightBlobStatus::UnsupportedVersion));
    BOOST_TEST(std::strcmp(tinymind::weightBlobStatusName(WeightBlobStatus::ParameterOutOfRange),
                           "parameter out of range") == 0);
    const WeightBlobStatus all[] = {WeightBlobStatus::Ok, WeightBlobStatus::TooSmall, WeightBlobStatus::BadMagic,
                                    WeightBlobStatus::BadHeaderCrc, WeightBlobStatus::UnsupportedVersion,
                                    WeightBlobStatus::LayoutMismatch, WeightBlobStatus::BadPayloadSize,
                                    WeightBlobStatus::BadPayloadCrc, WeightBlobStatus::ParameterOutOfRange};
    for (const WeightBlobStatus s : all)
    {
        BOOST_TEST(std::strcmp(tinymind::weightBlobStatusName(s), "unknown") != 0);
    }
    BOOST_TEST(std::strcmp(tinymind::weightBlobStatusName(static_cast<WeightBlobStatus>(200)), "unknown") == 0);
}
