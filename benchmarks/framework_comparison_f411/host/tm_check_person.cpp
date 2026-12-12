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

// Host check of TFLite Micro's person detection model (gen/make_person.py):
// the default arena plan, overlap="all" and the row-streamed stage must give
// the same output hash over the generated test inputs, and it must be the
// one fw/backend.hpp expects (which TFLM reproduces on the board).
#include "person_data.h"
#include "person_model.hpp"
#include "person_all.hpp"
#include "person_rows.hpp"
#include "backend.hpp"

#include <cstdio>

namespace
{

template<std::size_t ArenaSize, typename Forward>
uint32_t hashModel(Forward forward)
{
    alignas(16) static int8_t arena[ArenaSize];
    uint32_t h = 0x811C9DC5u;
    for (int s = 0; s < PERSON_N_TEST; ++s)
    {
        int8_t out[PERSON_N_OUT];
        forward(person_test_x_i8 + s * PERSON_N_IN, out, arena);
        for (int k = 0; k < PERSON_N_OUT; ++k)
        {
            h ^= static_cast<uint8_t>(out[k]);
            h *= 0x01000193u;
        }
    }
    return h;
}

} // namespace

int main()
{
    namespace P = tm_person;
    const uint32_t plain = hashModel<P::kModelArenaSize>(
        [](const int8_t* x, int8_t* y, int8_t* a) { P::forward(x, y, a); });
    const uint32_t all = hashModel<P::all::kModelArenaSize>(
        [](const int8_t* x, int8_t* y, int8_t* a) { P::all::forward(x, y, a); });
    const uint32_t rows = hashModel<P::rows::kModelArenaSize>(
        [](const int8_t* x, int8_t* y, int8_t* a) { P::rows::forward(x, y, a); });
    std::printf("person hash 0x%08X, overlap=all 0x%08X, row-streamed 0x%08X (expect 0x%08X)\n",
                plain, all, rows, TM_PERSON_HASH);
    std::printf("person arena %u B, overlap=all %u B, row-streamed %u B (layers 0 to %u streamed)\n",
                static_cast<unsigned>(P::kModelArenaSize), static_cast<unsigned>(P::all::kModelArenaSize),
                static_cast<unsigned>(P::rows::kModelArenaSize),
                static_cast<unsigned>(P::rows::kModelRowStreamLayers - 1));
    return (plain == TM_PERSON_HASH && all == TM_PERSON_HASH && rows == TM_PERSON_HASH) ? 0 : 1;
}
