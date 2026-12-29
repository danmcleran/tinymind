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

// Compile-time limits on the number of products in one sum, for the recurrent
// cells (cpp/qlstm.hpp, qgru.hpp, qcfc.hpp, qlstmsequence.hpp), the
// mixture-of-experts routers (qmoe.hpp) and the neuro-fuzzy consequent
// (qanfis.hpp), and on the width of a Q format in the integer bridge
// (qbridge.hpp), the length of an axis whose largest index the output type
// holds (QArgMax, qminmax.hpp), the storage types of the LSTM and GRU cells and
// the input type of the state-space layers (qssm.hpp), and on the number of
// bands of QMfcc (qmel.hpp), of output pixels test-time adaptation samples
// (qtta.hpp), of class scores detection post-processing indexes
// (qdetection.hpp) and of classes temporal uncertainty tells apart
// (quncertainty.hpp), driven by the qsum_static_regressions make target.
//
// Built clean, it instantiates the largest layers an int32_t holds, and larger
// ones with an int64_t. Each QSUM_BAD=n build asks for one product too many, for
// more than an int16_t holds (one), or for a type the layer cannot run with, and
// must fail to compile with that layer's message. The types are only declared,
// never run.

#define TINYMIND_ENABLE_QUANTIZATION 1

#include "qanfis.hpp"
#include "qbridge.hpp"
#include "qcfc.hpp"
#include "qdetection.hpp"
#include "qgru.hpp"
#include "qlstm.hpp"
#include "qlstmsequence.hpp"
#include "qmel.hpp"
#include "qminmax.hpp"
#include "qmoe.hpp"
#include "qssm.hpp"
#include "qtta.hpp"
#include "quncertainty.hpp"

namespace
{
    // I and H are the numbers of inputs and hidden units, B the trunk's width.
    template<std::size_t I, std::size_t H>
    using Lstm = tinymind::QLSTMCell<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, I, H>;
    template<std::size_t I, std::size_t H>
    using Gru = tinymind::QGRUCell<int8_t, int8_t, int32_t, int8_t, int8_t, I, H>;
    // The same cells by their gate and state types.
    template<typename Gate, typename Cell>
    using LstmTypes = tinymind::QLSTMCell<int8_t, int8_t, int32_t, Gate, int8_t, Cell, 1, 1>;
    template<typename Gate, typename Hidden>
    using GruTypes = tinymind::QGRUCell<int8_t, int8_t, int32_t, Gate, Hidden, 1, 1>;
    template<std::size_t I, std::size_t H, std::size_t B>
    using Cfc = tinymind::QCfCCell<int8_t, int8_t, int32_t, int8_t, I, H, B>;
    template<std::size_t I, std::size_t H>
    using Sequence = tinymind::QLSTMSequence<int8_t, I, H, 1>;
    template<typename A, std::size_t I>
    using Top1 = tinymind::QMixtureOfExperts<int8_t, int8_t, A, int8_t, I, 1, 2>;
    template<typename A, std::size_t I>
    using TopK = tinymind::QTopKMixtureOfExperts<int8_t, int8_t, A, int8_t, I, 1, 2, 1>;
    template<typename A, std::size_t I>
    using Fuzzy = tinymind::QAnfis<int8_t, int8_t, uint16_t, A, int8_t, I, 1, 1>;

    template<typename Input>
    using StateSpace = tinymind::QStateSpace1D<Input, int32_t, int8_t, 1, 1>;
    template<typename Input>
    using Selective = tinymind::QSelectiveStateSpace1D<Input, int32_t, int8_t, 1, 1>;

    // What both directions of the integer bridge take their raw type from.
    template<unsigned Fixed, unsigned Fraction>
    using Bridge = tinymind::detail::IntegerBridgeFormat<tinymind::QValue<Fixed, Fraction, true> >;

    template<typename Index, std::size_t Axis>
    using ArgMax = tinymind::QArgMax<int8_t, Index, 1, Axis, 1>;

    // A layer of H x W output pixels.
    template<std::size_t H, std::size_t W>
    using Pixels = tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, 1, 1>;

    // Boxes x Classes scores, no background column.
    template<std::size_t Boxes, std::size_t Classes, bool Regular>
    using Detection = tinymind::QDetectionPostProcess<Boxes, Classes, Classes, 1, Regular>;

    const std::size_t N = 65793u;            // 128 * 255 * N fits int32_t

    // The size of a type without an object of it.
    const std::size_t sizes[] = {
        sizeof(LstmTypes<int8_t, int8_t>), sizeof(LstmTypes<int8_t, int16_t>), sizeof(GruTypes<int8_t, int8_t>),
        sizeof(Lstm<N, N>), sizeof(Gru<N, N>), sizeof(Cfc<N, N, N>), sizeof(Sequence<N, N>),
        sizeof(Top1<int32_t, N>), sizeof(TopK<int32_t, N>), sizeof(Fuzzy<int32_t, N>),
        sizeof(Top1<int16_t, 1>), sizeof(Fuzzy<int16_t, 1>),
        sizeof(Top1<int64_t, N + 1u>), sizeof(TopK<int64_t, N + 1u>), sizeof(Fuzzy<int64_t, N + 1u>),
        sizeof(Bridge<16, 16>), sizeof(Bridge<8, 24>),
        sizeof(ArgMax<int8_t, 128>), sizeof(ArgMax<uint8_t, 256>), sizeof(ArgMax<int16_t, 32768>), sizeof(ArgMax<std::size_t, N>),
        sizeof(StateSpace<int16_t>), sizeof(StateSpace<uint16_t>), sizeof(Selective<int16_t>), sizeof(Selective<uint16_t>),
        sizeof(tinymind::QMfcc<65535, 1>),
        sizeof(tinymind::QTTACalibrator<Pixels<65536, 32768>, 1>), sizeof(tinymind::QTTAAdapter<Pixels<65536, 32768>, 1>),
        sizeof(tinymind::QTTACalibrator<Pixels<65536, 32769>, 2>),
        // 2^32 scores in the regular form; the fast form keeps no such index.
        sizeof(Detection<32768, 131072, true>), sizeof(Detection<32768, 131073, false>),
        sizeof(Detection<1, 2147483648u, true>), sizeof(Detection<1, 2147483648u, false>),
        sizeof(tinymind::QTemporalUncertainty<65536>)};

#if defined(QSUM_BAD)
    // The bad builds, in the order of the Makefile's list of messages.
    template<int I> struct Bad;
    template<> struct Bad<1> { typedef Lstm<N + 1u, 1> type; };
    template<> struct Bad<2> { typedef Lstm<1, N + 1u> type; };
    template<> struct Bad<3> { typedef Gru<N + 1u, 1> type; };
    template<> struct Bad<4> { typedef Gru<1, N + 1u> type; };
    template<> struct Bad<5> { typedef Cfc<N + 1u, 1, 1> type; };
    template<> struct Bad<6> { typedef Cfc<1, N + 1u, 1> type; };
    template<> struct Bad<7> { typedef Cfc<1, 1, N + 1u> type; };
    template<> struct Bad<8> { typedef Sequence<N + 1u, 1> type; };
    template<> struct Bad<9> { typedef Sequence<1, N + 1u> type; };
    template<> struct Bad<10> { typedef Top1<int32_t, N + 1u> type; };
    template<> struct Bad<11> { typedef TopK<int32_t, N + 1u> type; };
    template<> struct Bad<12> { typedef Fuzzy<int32_t, N + 1u> type; };
    template<> struct Bad<13> { typedef Top1<int16_t, 2> type; };
    template<> struct Bad<14> { typedef Fuzzy<int16_t, 2> type; };
    template<> struct Bad<15> { typedef Bridge<32, 32> type; };
    template<> struct Bad<16> { typedef Bridge<17, 16> type; };
    template<> struct Bad<17> { typedef ArgMax<int8_t, 129> type; };
    template<> struct Bad<18> { typedef ArgMax<uint8_t, 257> type; };
    template<> struct Bad<19> { typedef LstmTypes<int16_t, int8_t> type; };
    template<> struct Bad<20> { typedef LstmTypes<int8_t, int32_t> type; };
    template<> struct Bad<21> { typedef LstmTypes<int8_t, uint16_t> type; };
    template<> struct Bad<22> { typedef GruTypes<int16_t, int8_t> type; };
    template<> struct Bad<23> { typedef GruTypes<int8_t, int16_t> type; };
    template<> struct Bad<24> { typedef GruTypes<int8_t, uint8_t> type; };
    template<> struct Bad<25> { typedef StateSpace<int32_t> type; };
    template<> struct Bad<26> { typedef Selective<int32_t> type; };
    template<> struct Bad<27> { typedef tinymind::QMfcc<65536, 1> type; };
    template<> struct Bad<28> { typedef tinymind::QTTACalibrator<Pixels<65536, 32769>, 1> type; };
    template<> struct Bad<29> { typedef tinymind::QTTAAdapter<Pixels<65536, 32769>, 1> type; };
    template<> struct Bad<30> { typedef Detection<32768, 131073, true> type; };
    template<> struct Bad<31> { typedef Detection<1, 2147483649u, false> type; };
    template<> struct Bad<32> { typedef tinymind::QTemporalUncertainty<65537> type; };
    const std::size_t bad = sizeof(Bad<QSUM_BAD>::type);
#else
    const std::size_t bad = 0;
#endif
}

int main()
{
    return ((sizes[0] > 0u) && (bad == 0u)) ? 0 : 1;
}
