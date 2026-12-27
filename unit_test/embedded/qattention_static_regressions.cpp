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

// Compile-time accumulator and score type checks for the int8 attention layers
// (cpp/qattention1d.hpp, qattention_softmax.hpp, qcausalattention1d.hpp,
// qcausalattention_softmax.hpp, qcrossattention.hpp) and QSoftmax1D
// (qsoftmax.hpp), driven by the qattention_static_regressions make target.
//
// Built clean, it instantiates the largest layers an int32_t accumulator holds,
// and int16_t projections with an int64_t. Each QATTENTION_BAD=n build asks
// for one value too many, or for an accumulator too narrow for the storage, and must
// fail to compile with that sum's message. The types are only declared, never
// run: the largest ones need gigabytes of scratch.

#define TINYMIND_ENABLE_QUANTIZATION 1

#include "qattention1d.hpp"
#include "qattention_softmax.hpp"
#include "qcausalattention1d.hpp"
#include "qcausalattention_softmax.hpp"
#include "qcrossattention.hpp"
#include "qmha.hpp"

namespace
{
    // Proj is the storage of Q, K, V and K^T V; S, E and P are the sequence,
    // embedding and projection sizes.
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using Linear = tinymind::QAttention1D<int8_t, int8_t, A, Proj, Proj, int8_t, S, E, P>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using Heads = tinymind::QMultiHeadLinearAttention1D<int8_t, int8_t, A, Proj, Proj, int8_t, S, E, P, 2>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using Softmax = tinymind::QAttentionSoftmax1D<int8_t, int8_t, A, Proj, int8_t, int8_t, int8_t, S, E, P>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using CausalLinear = tinymind::QCausalAttention1D<int8_t, int8_t, A, Proj, Proj, int8_t, S, E, P>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using CausalSoftmax = tinymind::QCausalAttentionSoftmax1D<int8_t, int8_t, A, Proj, int8_t, int8_t, int8_t, 1, E, P, S>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using CrossLinear = tinymind::QCrossAttention1D<int8_t, int8_t, A, Proj, Proj, int8_t, 1, S, E, P>;
    template<typename A, typename Proj, std::size_t S, std::size_t E, std::size_t P>
    using CrossSoftmax = tinymind::QCrossAttentionSoftmax1D<int8_t, int8_t, A, Proj, int8_t, int8_t, int8_t, 1, S, E, P>;

    // The softmax layers by the type of the scores their exp table is read with.
    template<typename Score>
    using SoftmaxScores = tinymind::QAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, Score, int8_t, int8_t, 1, 1, 1>;
    template<typename Score>
    using CausalScores = tinymind::QCausalAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, Score, int8_t, int8_t, 1, 1, 1, 1>;
    template<typename Score>
    using CrossScores = tinymind::QCrossAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, Score, int8_t, int8_t, 1, 1, 1, 1>;
    template<typename Score>
    using Row = tinymind::QSoftmax1D<Score, int8_t, 1, 1>;

    const std::size_t MaxE = 65793u;         // 128 * 255 * MaxE fits int32_t
    const std::size_t MaxP = 33025u;         // 255 * 255 * MaxP

    // The size of a type without an object of it.
    const std::size_t sizes[] = {
        sizeof(Linear<int32_t, int8_t, MaxP, MaxE, 1>), sizeof(Linear<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(Heads<int32_t, int8_t, MaxP, MaxE, 1>),
        sizeof(Softmax<int32_t, int8_t, MaxP, MaxE, 1>), sizeof(Softmax<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(CausalLinear<int32_t, int8_t, 1000000u, MaxE, 1>), sizeof(CausalLinear<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(CausalSoftmax<int32_t, int8_t, MaxP, MaxE, 1>), sizeof(CausalSoftmax<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(CrossLinear<int32_t, int8_t, MaxP, MaxE, 1>), sizeof(CrossLinear<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(CrossSoftmax<int32_t, int8_t, MaxP, MaxE, 1>), sizeof(CrossSoftmax<int32_t, int8_t, 1, 1, MaxP>),
        sizeof(Linear<int64_t, int16_t, MaxP + 1u, MaxE + 1u, 256>), sizeof(Softmax<int64_t, int16_t, 1024, MaxE + 1u, 256>),
        sizeof(CausalLinear<int64_t, int16_t, 1024, 256, 256>), sizeof(CausalSoftmax<int64_t, int16_t, 1024, 256, 256>),
        sizeof(CrossLinear<int64_t, int16_t, MaxP + 1u, 256, 256>), sizeof(CrossSoftmax<int64_t, int16_t, 1024, 256, 256>),
        sizeof(Row<int8_t>), sizeof(Row<uint8_t>)};

#if defined(QATTENTION_BAD)
    // The bad builds, in the order of the Makefile's list of messages.
    template<int N> struct Bad;
    template<> struct Bad<1> { typedef Linear<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<2> { typedef Linear<int32_t, int8_t, MaxP + 1u, 1, 1> type; };
    template<> struct Bad<3> { typedef Linear<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<4> { typedef Linear<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<5> { typedef Softmax<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<6> { typedef Softmax<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<7> { typedef Softmax<int32_t, int8_t, MaxP + 1u, 1, 1> type; };
    template<> struct Bad<8> { typedef Softmax<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<9> { typedef CausalLinear<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<10> { typedef CausalLinear<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<11> { typedef CausalLinear<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<12> { typedef CausalSoftmax<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<13> { typedef CausalSoftmax<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<14> { typedef CausalSoftmax<int32_t, int8_t, MaxP + 1u, 1, 1> type; };
    template<> struct Bad<15> { typedef CausalSoftmax<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<16> { typedef CrossLinear<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<17> { typedef CrossLinear<int32_t, int8_t, MaxP + 1u, 1, 1> type; };
    template<> struct Bad<18> { typedef CrossLinear<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<19> { typedef CrossLinear<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<20> { typedef CrossSoftmax<int32_t, int8_t, 1, MaxE + 1u, 1> type; };
    template<> struct Bad<21> { typedef CrossSoftmax<int32_t, int8_t, 1, 1, MaxP + 1u> type; };
    template<> struct Bad<22> { typedef CrossSoftmax<int32_t, int8_t, MaxP + 1u, 1, 1> type; };
    template<> struct Bad<23> { typedef CrossSoftmax<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<24> { typedef Heads<int32_t, int16_t, 1, 1, 1> type; };
    template<> struct Bad<25> { typedef SoftmaxScores<int16_t> type; };
    template<> struct Bad<26> { typedef CausalScores<int16_t> type; };
    template<> struct Bad<27> { typedef CrossScores<int16_t> type; };
    template<> struct Bad<28> { typedef Row<int16_t> type; };
    const std::size_t bad = sizeof(Bad<QATTENTION_BAD>::type);
#else
    const std::size_t bad = 0;
#endif
}

int main()
{
    return ((sizes[0] > 0u) && (bad == 0u)) ? 0 : 1;
}
