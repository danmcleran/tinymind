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
#include "qaffine.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Weight blobs: a generated model's trained constants in one byte image, so
 * that the code can be flashed once and the weights replaced later (over the
 * air, from an SD card, from another flash bank) without rebuilding it.
 *
 * The code generator's weights_blob option writes a model.hpp whose layers
 * read every trained value (weights, biases, requantizers, zero points, the
 * add and softmax parameters, activation tables, the model's input and
 * output grids) from a ModelParams struct, and a blob that fills it. Its
 * generated bindWeights() checks a blob with checkWeightBlob() and then
 * fills ModelParams: int8 and uint8 arrays (weights, palette indices and
 * tables, activation tables) are pointed at in place, so they stay in flash;
 * int32 values and requantizers are decoded into ModelParams (RAM), field by
 * field from little-endian bytes, so the blob needs no alignment and the
 * host and target may differ in endianness.
 *
 * Layout, all integers little-endian:
 *
 *   offset  size  field
 *        0     4  magic, "TMWB" (0x42574D54)
 *        4     2  format version (1)
 *        6     2  header size (32)
 *        8     4  layout hash: the generated code's architecture (layer
 *                 kinds and shapes, field names, kinds and counts); a blob
 *                 for a different architecture is refused
 *       12     4  payload size in bytes
 *       16     4  CRC-32 of the payload
 *       20     4  model version, the writer's choice (a training run, a date)
 *       24     4  reserved, 0
 *       28     4  CRC-32 of bytes 0 to 27
 *       32        payload: the fields in order, each starting at a multiple
 *                 of 4 bytes from the payload's start
 *
 * CRC-32 is the IEEE one (zlib's crc32, reflected polynomial 0xEDB88320).
 * It detects corruption, not tampering: a blob from an untrusted channel
 * should be authenticated (signed) by the update mechanism before it is
 * bound. A blob that passes the checks is still range-checked as it is
 * decoded: every requantizer, shift and clamp must be one the layers are
 * defined for, so a bad blob is refused rather than run.
 */

namespace tinymind {

    constexpr uint32_t kWeightBlobMagic = 0x42574D54u; // "TMWB"
    constexpr uint16_t kWeightBlobFormatVersion = 1u;
    constexpr std::size_t kWeightBlobHeaderSize = 32u;

    enum class WeightBlobStatus : uint8_t
    {
        Ok = 0,
        TooSmall,            // shorter than the header plus the payload it announces
        BadMagic,            // not a weight blob
        BadHeaderCrc,        // the header is corrupt
        UnsupportedVersion,  // a format version or header size this code does not read
        LayoutMismatch,      // the blob is for a different architecture
        BadPayloadSize,      // the payload's size is not the one this architecture needs
        BadPayloadCrc,       // the payload is corrupt
        ParameterOutOfRange  // a requantizer, shift or clamp the layers are not defined for
    };

    inline const char* weightBlobStatusName(WeightBlobStatus status)
    {
        switch (status)
        {
        case WeightBlobStatus::Ok:
            return "ok";
        case WeightBlobStatus::TooSmall:
            return "too small";
        case WeightBlobStatus::BadMagic:
            return "bad magic";
        case WeightBlobStatus::BadHeaderCrc:
            return "bad header CRC";
        case WeightBlobStatus::UnsupportedVersion:
            return "unsupported version";
        case WeightBlobStatus::LayoutMismatch:
            return "layout mismatch";
        case WeightBlobStatus::BadPayloadSize:
            return "bad payload size";
        case WeightBlobStatus::BadPayloadCrc:
            return "bad payload CRC";
        case WeightBlobStatus::ParameterOutOfRange:
            return "parameter out of range";
        }
        return "unknown";
    }

    /**
     * The header fields a caller may want after a successful check.
     */
    struct WeightBlobHeader
    {
        uint32_t layout_hash;
        uint32_t payload_size;
        uint32_t payload_crc;
        uint32_t model_version;
    };

    inline uint32_t readLE16(const uint8_t* p)
    {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    }

    inline uint32_t readLE32(const uint8_t* p)
    {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }

    inline int32_t readLE32Signed(const uint8_t* p)
    {
        // Two's complement without an implementation-defined conversion.
        const uint32_t u = readLE32(p);
        return (u & 0x80000000u) != 0u
            ? -static_cast<int32_t>(~u) - 1
            : static_cast<int32_t>(u);
    }

    /**
     * Continue a CRC-32 (IEEE) over n bytes. Start from 0; the result after
     * the last byte is the CRC. Four bits at a time from a 16-entry table,
     * which is 64 bytes of flash.
     */
    inline uint32_t crc32Update(uint32_t crc, const uint8_t* data, std::size_t n)
    {
        static const uint32_t kTable[16] = {
            0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
            0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu, 0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
        crc = ~crc;
        for (std::size_t i = 0; i < n; ++i)
        {
            crc ^= static_cast<uint32_t>(data[i]);
            crc = (crc >> 4) ^ kTable[crc & 15u];
            crc = (crc >> 4) ^ kTable[crc & 15u];
        }
        return ~crc;
    }

    inline uint32_t crc32(const uint8_t* data, std::size_t n)
    {
        return crc32Update(0u, data, n);
    }

    /**
     * Check a blob's header and payload against the architecture the code
     * was generated for (layoutHash, payloadSize). On Ok, header (when not
     * nullptr) receives the header's fields.
     */
    inline WeightBlobStatus checkWeightBlob(const uint8_t* blob, std::size_t size, uint32_t layoutHash,
                                            uint32_t payloadSize, WeightBlobHeader* header)
    {
        if (blob == nullptr || size < kWeightBlobHeaderSize)
        {
            return WeightBlobStatus::TooSmall;
        }
        if (readLE32(blob) != kWeightBlobMagic)
        {
            return WeightBlobStatus::BadMagic;
        }
        if (crc32(blob, 28u) != readLE32(blob + 28))
        {
            return WeightBlobStatus::BadHeaderCrc;
        }
        if (readLE16(blob + 4) != kWeightBlobFormatVersion || readLE16(blob + 6) != kWeightBlobHeaderSize)
        {
            return WeightBlobStatus::UnsupportedVersion;
        }
        if (readLE32(blob + 8) != layoutHash)
        {
            return WeightBlobStatus::LayoutMismatch;
        }
        const uint32_t announced = readLE32(blob + 12);
        if (announced != payloadSize)
        {
            return WeightBlobStatus::BadPayloadSize;
        }
        if (size - kWeightBlobHeaderSize < announced)
        {
            return WeightBlobStatus::TooSmall;
        }
        const uint32_t payloadCrc = readLE32(blob + 16);
        if (crc32(blob + kWeightBlobHeaderSize, announced) != payloadCrc)
        {
            return WeightBlobStatus::BadPayloadCrc;
        }
        if (header != nullptr)
        {
            header->layout_hash = layoutHash;
            header->payload_size = announced;
            header->payload_crc = payloadCrc;
            header->model_version = readLE32(blob + 20);
        }
        return WeightBlobStatus::Ok;
    }

    namespace weight_blob {

        /**
         * Field decoders for a generated bindWeights(). Each returns false
         * for a value the layers are not defined for, leaving the rest of
         * the work to the caller (which then refuses the blob). They stay
         * out of line: bindWeights() calls them once per field, and inlined
         * they made it 2.3 KB on the Cortex-M0+ for the digits model.
         */

        TINYMIND_NOINLINE inline void readInt32s(const uint8_t* p, std::size_t n, int32_t* out)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                out[i] = readLE32Signed(p + 4u * i);
            }
        }

        // int16 values, two bytes each (an SVDF's int16 time weights).
        TINYMIND_NOINLINE inline void readInt16s(const uint8_t* p, std::size_t n, int16_t* out)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                const uint32_t u = readLE16(p + 2u * i);
                out[i] = static_cast<int16_t>(static_cast<int32_t>(u) - (((u & 0x8000u) != 0u) ? 65536 : 0));
            }
        }

        TINYMIND_NOINLINE inline bool readInt32(const uint8_t* p, int32_t lo, int32_t hi, int32_t& out)
        {
            out = readLE32Signed(p);
            return out >= lo && out <= hi;
        }

        // An int8 scalar is stored in four bytes as an int32.
        TINYMIND_NOINLINE inline bool readInt8(const uint8_t* p, int8_t& out)
        {
            const int32_t v = readLE32Signed(p);
            out = static_cast<int8_t>((v < -128) ? -128 : ((v > 127) ? 127 : v));
            return v >= -128 && v <= 127;
        }

        // A float is stored as its IEEE 754 binary32 bits.
        TINYMIND_NOINLINE inline void readFloat(const uint8_t* p, float& out)
        {
            static_assert(sizeof(float) == 4, "IEEE 754 binary32 float.");
            const uint32_t bits = readLE32(p);
            const uint8_t* const b = reinterpret_cast<const uint8_t*>(&bits);
            uint8_t* const o = reinterpret_cast<uint8_t*>(&out);
            for (std::size_t i = 0; i < 4; ++i)
            {
                o[i] = b[i];
            }
        }

        // 12 bytes each: multiplier, shift, then zero point, qmin, qmax as
        // int8 and one byte of padding. The multiplier must be >= 0, the
        // shift in [-31, 31] and qmin <= qmax.
        TINYMIND_NOINLINE inline bool readRequantizers(const uint8_t* p, std::size_t n, Requantizer<int32_t, int8_t>* out)
        {
            bool ok = true;
            for (std::size_t i = 0; i < n; ++i)
            {
                const uint8_t* const r = p + 12u * i;
                out[i].multiplier = readLE32Signed(r);
                out[i].shift = readLE32Signed(r + 4);
                out[i].zero_point = static_cast<int8_t>(static_cast<int32_t>(r[8] ^ 0x80u) - 128);
                out[i].qmin = static_cast<int8_t>(static_cast<int32_t>(r[9] ^ 0x80u) - 128);
                out[i].qmax = static_cast<int8_t>(static_cast<int32_t>(r[10] ^ 0x80u) - 128);
                ok = ok && out[i].multiplier >= 0 && out[i].shift >= -31 && out[i].shift <= 31 &&
                     out[i].qmin <= out[i].qmax;
            }
            return ok;
        }

        inline bool readRequantizer(const uint8_t* p, Requantizer<int32_t, int8_t>& out)
        {
            return readRequantizers(p, 1u, &out);
        }

    } // namespace weight_blob

} // namespace tinymind
