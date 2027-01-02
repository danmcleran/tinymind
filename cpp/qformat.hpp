/**
* Copyright (c) 2020 Intel Corporation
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

#if TINYMIND_ENABLE_OSTREAMS
#include <ostream>
#endif // TINYMIND_ENABLE_OSTREAMS

#include "typeChooser.hpp"
#include "include/tinymind_rounding.hpp"
#include "include/tinymind_traits.hpp"

#ifndef UINT64_MAX
#define UINT64_MAX 0xFFFFFFFFFFFFFFFFULL
#endif // UINT64_MAX

namespace tinymind {

#if TINYMIND_CHECK_QVALUE_OVERFLOW
    // Defined by the program; see tinymind_platform.hpp.
    void onQValueOverflow();
#endif // TINYMIND_CHECK_QVALUE_OVERFLOW

    // The rounding/saturation policies below are bounded-model-checked for
    // overflow/UB freedom and range-correctness by formal/cbmc_qformat.cpp
    // (CBMC cannot type-check the templated form, so that harness proves a
    // concrete transcription of this exact arithmetic).
    typedef enum
    {
        AdditionOp,
        SubtractionOp,
        MultiplicationOp,
        DivisionOp,
    } OperatorType_e;

    template<typename T, unsigned NumberOfFractionalBits>
    class RoundUpPolicy
    {
    public:
        static T round(const T& value)
        {
            T result(value);

            //Round up. The half-LSB mask is built in T: as an int it was
            // undefined for NumberOfFractionalBits > 32 and, at exactly 32, the
            // sign-extended INT_MIN mask picked up every bit above bit 31.
            result = result + ((result & ((static_cast<T>(1) << NumberOfFractionalBits) >> 1)) << 1);
            result >>= NumberOfFractionalBits;

            return result;
        }
    };

    template<typename T, unsigned NumberOfFractionalBits>
    class TruncatePolicy
    {
    public:
        static T round(const T& value)
        {
            T result(value);

            result >>= NumberOfFractionalBits;

            return result;
        }
    };

    // The unsigned type of the same width as T. Wrap-around addition and
    // subtraction are done in it because signed overflow is undefined while
    // unsigned arithmetic is defined modulo 2^N.
    template<typename T>
    struct UnsignedCounterpart
    {
        typedef T Type;
    };

    template<>
    struct UnsignedCounterpart<int8_t>
    {
        typedef uint8_t Type;
    };

    template<>
    struct UnsignedCounterpart<int16_t>
    {
        typedef uint16_t Type;
    };

    template<>
    struct UnsignedCounterpart<int32_t>
    {
        typedef uint32_t Type;
    };

    template<>
    struct UnsignedCounterpart<int64_t>
    {
        typedef uint64_t Type;
    };

#ifdef __SIZEOF_INT128__
    template<>
    struct UnsignedCounterpart<__int128_t>
    {
        typedef __uint128_t Type;
    };
#endif // __SIZEOF_INT128__

    template<typename T>
    class WrapPolicy // No saturation - just return the value (wrap-around behavior)
    {
    public:
        static T saturate(const T& origValue, const T& target, const T& minValue, const T& maxValue, const OperatorType_e opType)
        {
            typedef typename UnsignedCounterpart<T>::Type UnsignedType;

            T result{};

            switch (opType)
            {
                case AdditionOp:
                    // Wrap in the unsigned counterpart: for a word at least as
                    // wide as int, origValue + target is signed overflow (UB).
                    result = static_cast<T>(static_cast<UnsignedType>(origValue) + static_cast<UnsignedType>(target));
                    break;
                case SubtractionOp:
                    result = static_cast<T>(static_cast<UnsignedType>(origValue) - static_cast<UnsignedType>(target));
                    break;
                case MultiplicationOp:
                    result = origValue * target;
                    break;
                case DivisionOp:
                    // A quotient by zero has no wrapped value, and the integer
                    // division was undefined behaviour (a trap on most hosts,
                    // an implementation-defined result on Cortex-M). It gives
                    // what MinMaxSaturatePolicy does: the bound for the
                    // numerator's sign, and 0 for 0 / 0.
                    if (target == 0)
                    {
                        result = (origValue > 0) ? maxValue : ((origValue < 0) ? minValue : static_cast<T>(0));
                    }
                    else
                    {
                        result = origValue / target;
                    }
                    break;
            }

            return result;
        }
    };

    template<typename T>
    class MinMaxSaturatePolicy // Clamp value to [minValue, maxValue] range
    {
    public:
        static T saturate(const T& origValue, const T& target, const T& minValue, const T& maxValue, const OperatorType_e opType)
        {
            T result{};
            switch (opType)
            {
                case AdditionOp:
                    if (target > 0)
                    {
                        // For an unsigned T at least as wide as int there is no
                        // promotion, so maxValue - target wraps when the addend
                        // exceeds the bound and the sum wrapped instead of
                        // clamping. Such an addend always overflows, since an
                        // unsigned origValue is never negative. (A signed
                        // maxValue - target cannot overflow, and a negative
                        // origValue can still absorb a large addend, so the
                        // shortcut is unsigned-only.)
                        const bool isUnsigned = (static_cast<T>(-1) > static_cast<T>(0));

                        if ((isUnsigned && (target > maxValue)) || (origValue > (maxValue - target)))
                        {
                            result = maxValue; // Saturate to maximum
                        }
                        else
                        {
                            result = origValue + target;  // Safe addition
                        }
                    }
                    else if (target < 0)
                    {
                        if (origValue < (minValue - target))
                        {
                            result = minValue; // Saturate to minimum
                        }
                        else
                        {
                            result = origValue + target;  // Safe addition
                        }
                    }
                    else
                    {
                        result = origValue; // Adding zero: no overflow possible
                    }
                    break;
                case SubtractionOp:
                    if (target > 0)
                    {
                        if (origValue < (minValue + target))
                        {
                            result = minValue;  // Saturate to minimum
                        }
                        else
                        {
                            result = origValue - target; // Safe subtraction
                        }
                    }
                    else if (target < 0)
                    {
                        if (origValue > (maxValue + target))
                        {
                            result = maxValue; // Saturate to maximum
                        }
                        else
                        {
                            result = origValue - target; // Safe subtraction
                        }
                    }
                    else
                    {
                        result = origValue; // Subtracting zero: no overflow possible
                    }
                    break;
                case MultiplicationOp:
                    // Check for multiplication overflow
                    if ((origValue * target) > maxValue)
                    {
                        result = maxValue;
                    // Check for multiplication underflow as well    
                    }
                    else if ((origValue * target) < minValue)
                    {
                        result = minValue;
                    }
                    else
                    {
                        result = origValue * target; // Safe multiplication
                    }
                    break;
                case DivisionOp:
                    if (target == 0) { // Handle division by zero first: the bound for the numerator's sign, 0 for 0 / 0
                        result = (origValue > 0) ? maxValue : ((origValue < 0) ? minValue : static_cast<T>(0));
                    }
                    else if ((origValue / target) > maxValue)
                    {
                        result = maxValue;
                    }
                    else if ((origValue / target) < minValue)
                    {
                        result = minValue;
                    }
                    else
                    {
                        result = origValue / target; // Safe division
                    }
                    break;
            }

            return result;
        }
    };

    template<typename T, unsigned NumberOfFixedBits, unsigned NumberOfFractionalBits, bool IsSigned>
    struct SignExtender
    {
        static const T SignBitMask = (static_cast<T>(1) << (NumberOfFixedBits + NumberOfFractionalBits - 1));
        // Every bit above the sign bit. Computed in T: going through size_t
        // truncated the mask to 32 bits on targets with a 32-bit size_t, so a
        // 64-bit intermediate was only sign-extended up to bit 31.
        static const T SignExtensionBits = static_cast<T>(~(SignBitMask | (SignBitMask - 1)));

        static void signExtend(T& value)
        {
            if (value & SignBitMask)
            {
                value |= SignExtensionBits;
            }
        }        
    };

    template<typename T, unsigned NumberOfFixedBits, unsigned NumberOfFractionalBits>
    struct SignExtender<T, NumberOfFixedBits, NumberOfFractionalBits, false>
    {
        static void signExtend(T& value)
        {
            (void)value; // Suppress unused parameter warning
        }
    };

    // Reduce a storage word to the value it represents at NumBits wide:
    // sign-extended from bit NumBits-1 for signed formats, masked for unsigned.
    // A format narrower than its word (e.g. Q8.16 in an int32_t) must keep the
    // bits above its width consistent with its sign, or a negative value reads
    // back as a large positive one. ValueType is the storage type, FieldType
    // its unsigned counterpart. A format that fills its word is already
    // canonical, so that case is a no-op.
    template<typename ValueType, typename FieldType, unsigned NumBits, bool IsSigned, bool FillsWord = (NumBits == (8 * sizeof(ValueType)))>
    struct FormatWidthNormalizer
    {
        static constexpr ValueType normalize(const ValueType value)
        {
            const FieldType mask = static_cast<FieldType>((static_cast<FieldType>(1) << NumBits) - 1);
            const FieldType signBit = static_cast<FieldType>(static_cast<FieldType>(1) << (NumBits - 1));
            const FieldType low = static_cast<FieldType>(static_cast<FieldType>(value) & mask);

            // (low ^ signBit) lies in [0, 2^NumBits), which ValueType holds
            // because NumBits is narrower than the word; subtracting signBit
            // then yields the signed value with no shift of a negative number.
            return static_cast<ValueType>(static_cast<ValueType>(low ^ signBit) - static_cast<ValueType>(signBit));
        }
    };

    template<typename ValueType, typename FieldType, unsigned NumBits>
    struct FormatWidthNormalizer<ValueType, FieldType, NumBits, false, false>
    {
        static constexpr ValueType normalize(const ValueType value)
        {
            const FieldType mask = static_cast<FieldType>((static_cast<FieldType>(1) << NumBits) - 1);

            return static_cast<ValueType>(static_cast<FieldType>(value) & mask);
        }
    };

    template<typename ValueType, typename FieldType, unsigned NumBits, bool IsSigned>
    struct FormatWidthNormalizer<ValueType, FieldType, NumBits, IsSigned, true>
    {
        static constexpr ValueType normalize(const ValueType value)
        {
            return value;
        }
    };

    template<typename SourceType, typename ResultType>
    struct NoShiftPolicy
    {
        static ResultType shift(const SourceType& value)
        {
            return static_cast<ResultType>(value);
        }
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftRightPolicy
    {
        static ResultType shift(const SourceType& value)
        {
            return static_cast<ResultType>(value >> (SourceNumberOfFractionalBits - ResultNumberOfFractionalBits));
        }
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftLeftPolicy
    {
        static ResultType shift(const SourceType& value)
        {
            return (static_cast<ResultType>(value) << (ResultNumberOfFractionalBits - SourceNumberOfFractionalBits));
        }
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits, bool IsSourceBigger>
    struct ShiftPolicySelectorShiftRequired
    {
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicySelectorShiftRequired<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, true>
    {
        typedef ShiftRightPolicy<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits> ShiftPolicyType;
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicySelectorShiftRequired<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, false>
    {
        typedef ShiftLeftPolicy<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits> ShiftPolicyType;
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits, bool NumberOfBitsEqual>
    struct ShiftPolicySelectorCheckForEqual
    {
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicySelectorCheckForEqual<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, true>
    {
        typedef NoShiftPolicy<SourceType, ResultType> ShiftPolicyType;
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicySelectorCheckForEqual<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, false>
    {
        typedef typename ShiftPolicySelectorShiftRequired<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, (SourceNumberOfFractionalBits > ResultNumberOfFractionalBits)>::ShiftPolicyType ShiftPolicyType;
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicySelector
    {
        typedef typename ShiftPolicySelectorCheckForEqual<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits, (SourceNumberOfFractionalBits == ResultNumberOfFractionalBits)>::ShiftPolicyType ShiftPolicyType;
    };

    template<typename SourceType, typename ResultType, unsigned SourceNumberOfFractionalBits, unsigned ResultNumberOfFractionalBits>
    struct ShiftPolicy
    {
        typedef typename ShiftPolicySelector<SourceType, ResultType, SourceNumberOfFractionalBits, ResultNumberOfFractionalBits>::ShiftPolicyType ShiftPolicyType;

        static ResultType shift(const SourceType& value)
        {
            const ResultType result = ShiftPolicyType::shift(value);

            return result;
        }
    };

    // Holds an int operand scaled by 2^frac, and the product of a value and an
    // int, exactly: 64 bits for words of up to 32 bits (|n| * 2^31 < 2^63),
    // 128 for 64-bit words.
    template<bool WordIsAtMost32Bits>
    struct IntegerOperandTypeChooser
    {
        typedef int64_t Type;
    };

#ifdef __SIZEOF_INT128__
    template<>
    struct IntegerOperandTypeChooser<false>
    {
        typedef __int128_t Type;
    };
#endif // __SIZEOF_INT128__

    template<unsigned NumBits, bool IsSigned>
    struct MultiplicationResultFullWidthFieldTypeChooser
    {
        static const unsigned FullWidthResult = FullWidthFieldTypeChooser<NumBits, IsSigned>::Result;
        typedef typename FullWidthFieldTypeChooser<(FullWidthResult << 1), IsSigned>::FullWidthValueType MultiplicationResultFullWidthValueType;
    };

    template<unsigned NumBits, bool IsSigned>
    struct DivisionResultFullWidthValueTypeChooser
    {
        static const unsigned FullWidthResult = FullWidthFieldTypeChooser<NumBits, IsSigned>::Result;
        typedef typename FullWidthFieldTypeChooser<(FullWidthResult << 1), IsSigned>::FullWidthValueType DivisionResultFullWidthValueType;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool IsSigned>
    struct QTypeChooser
    {
        typedef typename FullWidthFieldTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::FixedPartFieldType                                         FixedPartFieldType;
        typedef typename FullWidthFieldTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::FractionalPartFieldType                                    FractionalPartFieldType;
        typedef typename FullWidthFieldTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::FullWidthFieldType                                         FullWidthFieldType;
        typedef typename FullWidthFieldTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::FullWidthValueType                                         FullWidthValueType;
        typedef typename MultiplicationResultFullWidthFieldTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::MultiplicationResultFullWidthValueType MultiplicationResultFullWidthValueType;
        typedef typename DivisionResultFullWidthValueTypeChooser<NumFixedBits + NumFractionalBits, IsSigned>::DivisionResultFullWidthValueType             DivisionResultFullWidthValueType;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool IsSigned>
    struct QValueMaxCalculator
    {
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits>
    struct QValueMaxCalculator<NumFixedBits, NumFractionalBits, false>
    {
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, false>::FixedPartFieldType      FixedPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, false>::FractionalPartFieldType FractionalPartFieldType;

        static const FixedPartFieldType MaxFixedPartValue      = (static_cast<FixedPartFieldType>((1ULL << NumFixedBits) - 1));
        static const FixedPartFieldType MaxFractionalPartValue = (static_cast<FractionalPartFieldType>((1ULL << NumFractionalBits) - 1));
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits>
    struct QValueMaxCalculator<NumFixedBits, NumFractionalBits, true>
    {
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, true>::FixedPartFieldType      FixedPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, true>::FractionalPartFieldType FractionalPartFieldType;

        static const FixedPartFieldType MaxFixedPartValue      = (static_cast<FixedPartFieldType>((1ULL << (NumFixedBits - 1)) - 1));
        static const FixedPartFieldType MaxFractionalPartValue = (static_cast<FractionalPartFieldType>((1ULL << NumFractionalBits) - 1));
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool IsSigned>
    struct QValueMinCalculator
    {
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits>
    struct QValueMinCalculator<NumFixedBits, NumFractionalBits, false>
    {
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, false>::FixedPartFieldType      FixedPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, false>::FractionalPartFieldType FractionalPartFieldType;

        static const FixedPartFieldType MinFixedPartValue      = 0;
        static const FixedPartFieldType MinFractionalPartValue = 0;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits>
    struct QValueMinCalculator<NumFixedBits, NumFractionalBits, true>
    {
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, true>::FixedPartFieldType      FixedPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, true>::FractionalPartFieldType FractionalPartFieldType;

        static const FixedPartFieldType MinFixedPartValue      = -static_cast<FixedPartFieldType>(1ULL << (NumFixedBits - 1));
        static const FixedPartFieldType MinFractionalPartValue = 0;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool IsSigned>
    struct QValueBounds
    {
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, IsSigned>::FullWidthFieldType FullWidthFieldType;
        
        // Get min value for fixed-point Q-format
        static FullWidthFieldType getMinValue()
        {
            FullWidthFieldType minFixedPart = static_cast<FullWidthFieldType>(QValueMinCalculator<NumFixedBits, NumFractionalBits, IsSigned>::MinFixedPartValue);
            return minFixedPart << NumFractionalBits;
        }

        // Get max value for fixed-point Q-format: the largest fixed part with
        // every fractional bit set (127.99609375 for Q8.8). Leaving the
        // fraction clear made MinMaxSaturatePolicy clamp a whole fixed-part
        // step early and the bridges clip below the format's range.
        static FullWidthFieldType getMaxValue()
        {
            const FullWidthFieldType maxFixedPart = QValueMaxCalculator<NumFixedBits, NumFractionalBits, IsSigned>::MaxFixedPartValue;
            const FullWidthFieldType fractionalBits = static_cast<FullWidthFieldType>((static_cast<FullWidthFieldType>(1) << NumFractionalBits) - 1);

            return static_cast<FullWidthFieldType>(static_cast<FullWidthFieldType>(maxFixedPart << NumFractionalBits) | fractionalBits);
        }
    };
    
    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
        template<typename, unsigned> class QValueRoundingPolicy = TruncatePolicy,
        template<typename> class QValueSaturatePolicy = WrapPolicy>

    struct QValue
    {
    public:
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::FullWidthValueType                     FullWidthValueType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::FixedPartFieldType                     FixedPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::FractionalPartFieldType                FractionalPartFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::FullWidthFieldType                     FullWidthFieldType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::MultiplicationResultFullWidthValueType MultiplicationResultFullWidthValueType;
        typedef typename QTypeChooser<NumFixedBits, NumFractionalBits, QValueIsSigned>::DivisionResultFullWidthValueType       DivisionResultFullWidthValueType;
        typedef QValueRoundingPolicy<MultiplicationResultFullWidthValueType, NumFractionalBits>                                RoundingPolicy;
        typedef QValueSaturatePolicy<FullWidthValueType>                                                                       SaturatePolicy;               // For addition and subtraction
        typedef QValueSaturatePolicy<MultiplicationResultFullWidthValueType>                                                   MultiplicationSaturatePolicy; // For multiplication
        typedef QValueSaturatePolicy<DivisionResultFullWidthValueType>                                                         DivisionSaturatePolicy;       // For division

        static FullWidthValueType QFormatMinValue() { return static_cast<FullWidthValueType>(QValueBounds<NumFixedBits, NumFractionalBits, QValueIsSigned>::getMinValue()); }
        static FullWidthValueType QFormatMaxValue() { return static_cast<FullWidthValueType>(QValueBounds<NumFixedBits, NumFractionalBits, QValueIsSigned>::getMaxValue()); }

        static const unsigned                NumberOfFixedBits      = NumFixedBits;
        static const unsigned                NumberOfFractionalBits = NumFractionalBits;
        static const bool                    IsSigned               = QValueIsSigned;
        static const FixedPartFieldType      MaxFixedPartValue      = QValueMaxCalculator<NumFixedBits, NumFractionalBits, QValueIsSigned>::MaxFixedPartValue;
        static const FractionalPartFieldType MaxFractionalPartValue = QValueMaxCalculator<NumFixedBits, NumFractionalBits, QValueIsSigned>::MaxFractionalPartValue;
        static const FixedPartFieldType      MinFixedPartValue      = QValueMinCalculator<NumFixedBits, NumFractionalBits, QValueIsSigned>::MinFixedPartValue;
        static const FractionalPartFieldType MinFractionalPartValue = QValueMinCalculator<NumFixedBits, NumFractionalBits, QValueIsSigned>::MinFractionalPartValue;

    private:
        typedef FormatWidthNormalizer<FullWidthValueType, FullWidthFieldType, NumberOfFixedBits + NumberOfFractionalBits, IsSigned> ValueNormalizer;
        typedef FormatWidthNormalizer<FullWidthValueType, FullWidthFieldType, NumberOfFixedBits, IsSigned>                          FixedPartNormalizer;

        // The whole value, always kept canonical for the format's width (see
        // FormatWidthNormalizer). The fixed and fractional parts are derived
        // from it arithmetically rather than through a bit-field union, so a
        // part-wise write can never leave the bits above the format's width
        // stale, and nothing reads an inactive union member.
        FullWidthValueType mValue;

        static constexpr FullWidthValueType normalize(const FullWidthValueType value)
        {
            return ValueNormalizer::normalize(value);
        }

        // value in the format's word. A value that does not fit wraps.
        template<typename WideType>
        static FullWidthValueType narrow(const WideType value)
        {
#if TINYMIND_CHECK_QVALUE_OVERFLOW
            if ((value < static_cast<WideType>(QFormatMinValue())) || (value > static_cast<WideType>(QFormatMaxValue())))
            {
                onQValueOverflow();
            }
#endif // TINYMIND_CHECK_QVALUE_OVERFLOW
            return normalize(static_cast<FullWidthValueType>(value));
        }

        // Addition or subtraction in the format's word, whose sum may wrap
        // before it can be looked at.
        static FullWidthValueType addOrSubtract(const FullWidthValueType left, const FullWidthValueType right, const OperatorType_e op)
        {
            const FullWidthValueType result = normalize(SaturatePolicy::saturate(left, right, QFormatMinValue(), QFormatMaxValue(), op));
#if TINYMIND_CHECK_QVALUE_OVERFLOW
            const FullWidthValueType limited = MinMaxSaturatePolicy<FullWidthValueType>::saturate(left, right, QFormatMinValue(), QFormatMaxValue(), op);
            if (is_same<SaturatePolicy, WrapPolicy<FullWidthValueType> >::value && (result != limited))
            {
                onQValueOverflow();
            }
#endif // TINYMIND_CHECK_QVALUE_OVERFLOW
            return result;
        }

        static FullWidthFieldType fractionalPartMask()
        {
            return static_cast<FullWidthFieldType>((static_cast<FullWidthFieldType>(1) << NumberOfFractionalBits) - 1);
        }

        // fixedPart * 2^frac + fractionalPart. Each part is first reduced to
        // its own width (the truncation the old bit-field store performed),
        // then the two are joined in the unsigned word: 2^frac itself is not
        // representable in the signed word when the format has one fixed bit
        // and fills it (Q1.15, Q1.31), so a signed multiply there overflows.
        static FullWidthValueType fromParts(const FixedPartFieldType& fixedPart, const FractionalPartFieldType& fractionalPart)
        {
            const FullWidthFieldType fixedBits = static_cast<FullWidthFieldType>(FixedPartNormalizer::normalize(static_cast<FullWidthValueType>(fixedPart)));
            const FullWidthFieldType fractionalBits = static_cast<FullWidthFieldType>(static_cast<FullWidthFieldType>(fractionalPart) & fractionalPartMask());
            const FullWidthFieldType word = static_cast<FullWidthFieldType>(static_cast<FullWidthFieldType>(fixedBits << NumberOfFractionalBits) | fractionalBits);

            return normalize(static_cast<FullWidthValueType>(word));
        }

        typedef typename IntegerOperandTypeChooser<(8 * sizeof(FullWidthValueType)) <= 32>::Type IntegerOperandType;
        typedef QValueSaturatePolicy<IntegerOperandType>                                             IntegerOperandSaturatePolicy;

        // An int operand of the whole-number operators, scaled to raw units.
        static IntegerOperandType scaledInteger(const int n)
        {
            return static_cast<IntegerOperandType>(n) * (static_cast<IntegerOperandType>(1) << NumberOfFractionalBits);
        }

        // Applies op to this value and an exact integer operand in a type wide
        // enough for both, then lets the policy wrap or saturate the exact
        // result. The operand used to be built as QValue(n, 0), which wrapped
        // an int outside the fixed part's range first (Q8.8: 200 became -56).
        FullWidthValueType applyInteger(const IntegerOperandType operand, const OperatorType_e op) const
        {
            const IntegerOperandType result = IntegerOperandSaturatePolicy::saturate(static_cast<IntegerOperandType>(mValue), operand,
                                                                                     static_cast<IntegerOperandType>(QFormatMinValue()),
                                                                                     static_cast<IntegerOperandType>(QFormatMaxValue()), op);

            return narrow(result);
        }

        // ++ and -- add or subtract 1.0. A signed format with one fixed bit
        // cannot hold 1.0, and when it also fills its word (Q1.15, Q1.31) the
        // step 2^frac converts to -1.0 in the signed word, so a saturating ++
        // moved the value down. Those formats step in the wider multiplication
        // type, where 1.0 always fits; every other format keeps the word-width
        // path.
        FullWidthValueType stepByOne(const OperatorType_e op) const
        {
            if (IsSigned && (NumberOfFixedBits == 1))
            {
                typedef MultiplicationResultFullWidthValueType WideType;

                const WideType one = static_cast<WideType>(static_cast<WideType>(1) << NumberOfFractionalBits);
                const WideType result = MultiplicationSaturatePolicy::saturate(static_cast<WideType>(mValue), one,
                                                                               static_cast<WideType>(QFormatMinValue()),
                                                                               static_cast<WideType>(QFormatMaxValue()), op);

                return narrow(result);
            }

            const FullWidthValueType one = static_cast<FullWidthValueType>(static_cast<FullWidthFieldType>(1) << NumberOfFractionalBits);

            return addOrSubtract(mValue, one, op);
        }

    public:
        // constexpr, so a table of QValues built from raw words (a generated
        // model's scales) is a compile-time constant that stays in flash.
        constexpr QValue() : mValue(0)
        {
        }

        // Copies are the compiler's own, so that a QValue is trivially
        // copyable: functions pass and return it in a register, and memcpy of
        // an array of them is valid.
        constexpr QValue(const QValue&) = default;
        QValue& operator=(const QValue&) = default;

        constexpr QValue(const FullWidthFieldType& value) : mValue(normalize(static_cast<FullWidthValueType>(value)))
        {
        }

        QValue(const FixedPartFieldType& fixedPart, const FractionalPartFieldType& fractionalPart)
        {
            this->mValue = fromParts(fixedPart, fractionalPart);
        }

        // A real number is refused wherever it would be cut to an integer on
        // the way in: QValue x = 0.5 compiled, and gave 0. fromReal(0.5) is
        // the number 0.5.
        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        QValue(const Real&) = delete;

        template<typename Fixed, typename Fraction,
                 typename enable_if<is_floating_point<Fixed>::value || is_floating_point<Fraction>::value, int>::type = 0>
        QValue(const Fixed&, const Fraction&) = delete;

        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        QValue& operator=(const Real&) = delete;

        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        QValue& operator*=(const Real&) = delete;

        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        QValue& operator/=(const Real&) = delete;

        /** The value whose word is raw: raw / 2^NumberOfFractionalBits. */
        static constexpr QValue fromRaw(const FullWidthValueType raw)
        {
            return QValue(static_cast<FullWidthFieldType>(raw));
        }

        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        static QValue fromRaw(const Real&) = delete;

        /** The whole number n, or the format's value nearest to it. */
        static QValue fromInteger(const int n)
        {
            const IntegerOperandType raw = scaledInteger(n);
            const IntegerOperandType lowest = static_cast<IntegerOperandType>(QFormatMinValue());
            const IntegerOperandType highest = static_cast<IntegerOperandType>(QFormatMaxValue());

            return fromRaw(static_cast<FullWidthValueType>((raw < lowest) ? lowest : ((raw > highest) ? highest : raw)));
        }

        template<typename Real, typename enable_if<is_floating_point<Real>::value, int>::type = 0>
        static QValue fromInteger(const Real&) = delete;

#if TINYMIND_ENABLE_FLOAT
        /**
         * The format's value nearest to x, ties away from zero; 0 for a NaN.
         * (ValueConverter, which reads weights from a file, rounds toward zero.)
         */
        template<typename Real>
        static QValue fromReal(const Real x)
        {
            static_assert(is_floating_point<Real>::value, "QValue::fromReal() takes a float or a double; use fromInteger() for a whole number.");

            // Two factors, so that 64 fractional bits work.
            const unsigned half = NumberOfFractionalBits / 2u;
            const Real raw = x * static_cast<Real>(1ULL << half) * static_cast<Real>(1ULL << (NumberOfFractionalBits - half));
            if (raw >= static_cast<Real>(QFormatMaxValue()))
            {
                return fromRaw(QFormatMaxValue());
            }
            if (raw <= static_cast<Real>(QFormatMinValue()))
            {
                return fromRaw(QFormatMinValue());
            }
            if (raw != raw)
            {
                return QValue();
            }

            // raw lies between the two ends, so the word holds its neighbors.
            FullWidthValueType word = static_cast<FullWidthValueType>(raw);
            const Real rest = raw - static_cast<Real>(word);
            if (rest >= static_cast<Real>(0.5))
            {
                word = static_cast<FullWidthValueType>(word + 1);
            }
            else if (rest <= static_cast<Real>(-0.5))
            {
                word = static_cast<FullWidthValueType>(word - 1);
            }
            return fromRaw(word);
        }
#endif // TINYMIND_ENABLE_FLOAT

        QValue& operator=(const FullWidthValueType& value)
        {
            mValue = normalize(value);

            return *this;
        }

        QValue& operator+=(const QValue& other)
        {
            mValue = addOrSubtract(mValue, other.mValue, AdditionOp);
            return *this;
        }

        // An integer (or any other non-QValue) operand is deleted for +=, -=,
        // == and !=. These members used to read an int as raw LSBs while q + n,
        // q < n and the other free operators read it as a whole number, so
        // q += 1 added one LSB but q + 1 added 1.0. The caller now says which:
        // q.addInteger(n) / q += QValue(n, 0) / q == QValue(n, 0) for a whole
        // number, q += QValue(raw) / q.getValue() == raw for raw LSBs.
        template<typename T>
        QValue& operator+=(const T&) = delete;

        template<typename T>
        QValue& operator-=(const T&) = delete;

        template<typename T>
        bool operator==(const T&) const = delete;

        template<typename T>
        bool operator!=(const T&) const = delete;

        // q + n and q - n with n a whole number, exact for every int.
        QValue& addInteger(const int n)
        {
            mValue = applyInteger(scaledInteger(n), AdditionOp);
            return *this;
        }

        QValue& subtractInteger(const int n)
        {
            mValue = applyInteger(scaledInteger(n), SubtractionOp);
            return *this;
        }

        // Negative, zero or positive as this value is below, equal to or above
        // the whole number n; exact for every int.
        int compareInteger(const int n) const
        {
            const IntegerOperandType value = static_cast<IntegerOperandType>(mValue);
            const IntegerOperandType other = scaledInteger(n);

            return (value < other) ? -1 : ((value > other) ? 1 : 0);
        }

        QValue& operator++()
        {
            mValue = stepByOne(AdditionOp);
            return *this;
        }

        QValue operator++(int)
        {
            QValue temp = *this; // Save copy of current value
            ++(*this); // Use pre-increment logic to increment
            return temp;
        }

        QValue& operator-=(const QValue& other)
        {
            mValue = addOrSubtract(mValue, other.mValue, SubtractionOp);
            return *this;
        }

        QValue& operator--()
        {
            mValue = stepByOne(SubtractionOp);
            return *this;
        }

        QValue operator--(int)
        {
            QValue temp = *this; // Save copy of current value
            --(*this); // Use pre-decrement logic to decrement
            return temp;
        }

        QValue& operator*=(const QValue& other)
        {
            MultiplicationResultFullWidthValueType left;
            MultiplicationResultFullWidthValueType right;
            MultiplicationResultFullWidthValueType result;

            // Scale the saturation bounds up by 2^frac. Expressed as a multiply
            // rather than a left shift: QFormatMinValue() is negative for signed
            // formats, and left-shifting a negative value is undefined behavior
            // before C++20. The wide result type holds the product without
            // overflow, so the multiply is well-defined and bit-identical.
            const MultiplicationResultFullWidthValueType scale = static_cast<MultiplicationResultFullWidthValueType>(1) << NumberOfFractionalBits;
            MultiplicationResultFullWidthValueType min = static_cast<MultiplicationResultFullWidthValueType>(QFormatMinValue()) * scale;
            MultiplicationResultFullWidthValueType max = static_cast<MultiplicationResultFullWidthValueType>(QFormatMaxValue()) * scale;

            left = static_cast<MultiplicationResultFullWidthValueType>(mValue);
            right = static_cast<MultiplicationResultFullWidthValueType>(other.mValue);
            SignExtender<MultiplicationResultFullWidthValueType, NumberOfFixedBits, NumberOfFractionalBits, IsSigned>::signExtend(left);
            SignExtender<MultiplicationResultFullWidthValueType, NumberOfFixedBits, NumberOfFractionalBits, IsSigned>::signExtend(right);

            result = MultiplicationSaturatePolicy::saturate(left, right, min, max, MultiplicationOp);
            result = RoundingPolicy::round(result);

            mValue = narrow(result);
            return *this;
        }

        // Multiply by a whole number, exact for every int.
        QValue& operator*=(const int multiplicand)
        {
            mValue = applyInteger(static_cast<IntegerOperandType>(multiplicand), MultiplicationOp);
            return *this;
        }

        QValue& operator/=(const QValue& other)
        {
            DivisionResultFullWidthValueType left;
            FullWidthValueType right;
            DivisionResultFullWidthValueType result;

            FullWidthValueType min = QFormatMinValue();
            FullWidthValueType max = QFormatMaxValue();

            left = static_cast<DivisionResultFullWidthValueType>(mValue);
            right = other.mValue;

            SignExtender<DivisionResultFullWidthValueType, NumberOfFixedBits, NumberOfFractionalBits, IsSigned>::signExtend(left);
            // Scale the dividend up by 2^frac. Multiply, not left shift: `left`
            // is sign-extended and may be negative, and left-shifting a negative
            // value is undefined behavior before C++20. The division-width type
            // holds the product without overflow, so this is bit-identical.
            left *= (static_cast<DivisionResultFullWidthValueType>(1) << NumberOfFractionalBits);

            result = DivisionSaturatePolicy::saturate(left, right, min, max, DivisionOp);

            mValue = narrow(result);
            return *this;
        }

        // Divide by a whole number (truncating towards zero), exact for every
        // int. A zero divisor gives the maximum for a positive value, the
        // minimum for a negative one and 0 for 0, under either policy, as for
        // a QValue divisor.
        QValue& operator/=(const int divisor)
        {
            mValue = applyInteger(static_cast<IntegerOperandType>(divisor), DivisionOp);
            return *this;
        }

        bool operator==(const QValue& other) const
        {
            return (mValue == other.mValue);
        }

        bool operator!=(const QValue& other) const
        {
            return (mValue != other.mValue);
        }

        void * operator new(size_t, void *p)
        {
            return p;
        }

#if TINYMIND_ENABLE_OSTREAMS
        friend std::ostream& operator<<(std::ostream& os, const QValue& value)
        {
            os << value.getValue();
            return os;
        }
#endif // TINYMIND_ENABLE_OSTREAMS
        /**
         * Takes another format's value, rounded down where this format has
         * fewer fractional bits. A value outside this format wraps or stops at
         * the nearest end, as this format's saturation policy says.
         */
        template<typename OtherQValueType>
        void convertFromOtherQValueType(const OtherQValueType& other)
        {
            typedef typename ShiftPolicy<
                                        typename OtherQValueType::FractionalPartFieldType,
                                        FractionalPartFieldType,
                                        OtherQValueType::NumberOfFractionalBits,
                                        NumberOfFractionalBits>::ShiftPolicyType ShiftPolicyType;
            typedef typename IntegerOperandTypeChooser<(sizeof(FullWidthValueType) <= 4) &&
                                                       (sizeof(typename OtherQValueType::FullWidthValueType) <= 4)>::Type WideType;

            // The value is outside the format exactly when its floor is. The
            // policy judges the floor as the sum of two numbers of its sign,
            // because it does not test a sum with 0.
            const WideType fixedPart = static_cast<WideType>(other.getFixedPart());
            const WideType step = static_cast<WideType>((fixedPart > 0) ? 1 : ((fixedPart < 0) ? -1 : 0));
            const WideType limited = QValueSaturatePolicy<WideType>::saturate(static_cast<WideType>(fixedPart - step), step,
                                                                              static_cast<WideType>(MinFixedPartValue),
                                                                              static_cast<WideType>(MaxFixedPartValue), AdditionOp);
            if (limited != fixedPart)
            {
                mValue = (limited < fixedPart) ? QFormatMaxValue() : QFormatMinValue();
                return;
            }

            mValue = fromParts(static_cast<FixedPartFieldType>(other.getFixedPart()), ShiftPolicyType::shift(other.getFractionalPart()));
        }

        // Floor of the value: the word shifted right by frac (as unsigned, so
        // no shift of a negative number), sign-extended at the fixed width.
        FixedPartFieldType getFixedPart() const
        {
            const FullWidthValueType shifted = static_cast<FullWidthValueType>(static_cast<FullWidthFieldType>(mValue) >> NumberOfFractionalBits);

            return static_cast<FixedPartFieldType>(FixedPartNormalizer::normalize(shifted));
        }

        FractionalPartFieldType getFractionalPart() const
        {
            return static_cast<FractionalPartFieldType>(static_cast<FullWidthFieldType>(mValue) & fractionalPartMask());
        }

        FullWidthValueType getValue() const
        {
            return static_cast<FullWidthValueType>(mValue);
        }

        void setValue(const FullWidthValueType& value)
        {
            mValue = normalize(value);
        }

        void setValue(const FixedPartFieldType& fixedPart, const FractionalPartFieldType& fractionalPart)
        {
            mValue = fromParts(fixedPart, fractionalPart);
        }

        static_assert(((8 * sizeof(FullWidthFieldType)) >= (NumberOfFixedBits + NumberOfFractionalBits)), "Incorrect type choice for ValueType.");
#ifdef __SIZEOF_INT128__
        static_assert((NumberOfFixedBits + NumberOfFractionalBits) <= 64, "Capped at 64 bits to support 128 bits in division operation.");
#else // __SIZEOF_INT128__
        static_assert((NumberOfFixedBits + NumberOfFractionalBits) <= 32, "Capped at 32 bits to support 64 bits in division operation.");
#endif // __SIZEOF_INT128__
    };

    /**
     * True only for QValue instantiations. The free arithmetic and comparison
     * operators below are function templates over any type; unconstrained, they
     * are found by argument-dependent lookup for unrelated types whose associated
     * namespaces include tinymind (e.g. std::vector<QValue> iterators, where
     * `it - 1` matched operator-(const QValueType&, int) and broke
     * std::vector<QValue>::push_back under C++17). Constrained with this trait,
     * they only participate for QValue operands.
     */
    template<typename T>
    struct IsQValue
    {
        static const bool value = false;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
        template<typename, unsigned> class QValueRoundingPolicy,
        template<typename> class QValueSaturatePolicy>
    struct IsQValue<QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> >
    {
        static const bool value = true;
    };

    namespace detail
    {
        // value / 2^NumberOfFractionalBits rounded toward zero.
        template<typename T, unsigned NumberOfFractionalBits, bool IsSigned>
        struct ShiftTowardZero
        {
            static T shift(const T& value)
            {
                if (value < 0)
                {
                    return -((-value) >> NumberOfFractionalBits);
                }

                return value >> NumberOfFractionalBits;
            }
        };

        template<typename T, unsigned NumberOfFractionalBits>
        struct ShiftTowardZero<T, NumberOfFractionalBits, false>
        {
            static T shift(const T& value)
            {
                return value >> NumberOfFractionalBits;
            }
        };

        // value / 2^NumberOfFractionalBits rounded to nearest, ties away from zero.
        template<typename T, unsigned NumberOfFractionalBits, bool IsSigned>
        struct ShiftNearest
        {
            static T shift(const T& value)
            {
                const T half = static_cast<T>((static_cast<T>(1) << NumberOfFractionalBits) >> 1);

                if (value < 0)
                {
                    return -(((-value) + half) >> NumberOfFractionalBits);
                }

                return (value + half) >> NumberOfFractionalBits;
            }
        };

        template<typename T, unsigned NumberOfFractionalBits>
        struct ShiftNearest<T, NumberOfFractionalBits, false>
        {
            static T shift(const T& value)
            {
                const T half = static_cast<T>((static_cast<T>(1) << NumberOfFractionalBits) >> 1);

                return (value + half) >> NumberOfFractionalBits;
            }
        };
    }

    namespace detail
    {
        // left * right with the same widening, sign extension and saturation
        // as operator*=, the final shift done by ShiftPolicy instead of the
        // format's rounding policy.
        template<template<typename, unsigned, bool> class ShiftPolicy,
            unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
            template<typename, unsigned> class QValueRoundingPolicy,
            template<typename> class QValueSaturatePolicy>
        QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> multiplyWithShift(
            const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& left,
            const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& right)
        {
            typedef QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> QValueType;
            typedef typename QValueType::MultiplicationResultFullWidthValueType WideType;

            const WideType scale = static_cast<WideType>(1) << NumFractionalBits;
            const WideType min = static_cast<WideType>(QValueType::QFormatMinValue()) * scale;
            const WideType max = static_cast<WideType>(QValueType::QFormatMaxValue()) * scale;
            WideType leftValue = static_cast<WideType>(left.getValue());
            WideType rightValue = static_cast<WideType>(right.getValue());

            SignExtender<WideType, NumFixedBits, NumFractionalBits, QValueIsSigned>::signExtend(leftValue);
            SignExtender<WideType, NumFixedBits, NumFractionalBits, QValueIsSigned>::signExtend(rightValue);

            const WideType product = QValueType::MultiplicationSaturatePolicy::saturate(leftValue, rightValue, min, max, MultiplicationOp);
            QValueType result;

            const WideType rounded = ShiftPolicy<WideType, NumFractionalBits, QValueIsSigned>::shift(product);
#if TINYMIND_CHECK_QVALUE_OVERFLOW
            if ((rounded < static_cast<WideType>(QValueType::QFormatMinValue())) || (rounded > static_cast<WideType>(QValueType::QFormatMaxValue())))
            {
                onQValueOverflow();
            }
#endif // TINYMIND_CHECK_QVALUE_OVERFLOW
            result.setValue(static_cast<typename QValueType::FullWidthValueType>(rounded));

            return result;
        }
    }

    // QValue overloads of the SGD products declared in tinymind_rounding.hpp,
    // which says why SGD needs them and holds the floating-point overloads.
    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
        template<typename, unsigned> class QValueRoundingPolicy,
        template<typename> class QValueSaturatePolicy>
    QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> multiplyRoundTowardZero(
        const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& left,
        const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& right)
    {
        return detail::multiplyWithShift<detail::ShiftTowardZero>(left, right);
    }

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
        template<typename, unsigned> class QValueRoundingPolicy,
        template<typename> class QValueSaturatePolicy>
    QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> multiplyRoundNearest(
        const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& left,
        const QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>& right)
    {
        return detail::multiplyWithShift<detail::ShiftNearest>(left, right);
    }

    template<bool Condition, typename T>
    struct QValueOperatorEnableIf
    {
    };

    template<typename T>
    struct QValueOperatorEnableIf<true, T>
    {
        typedef T type;
    };

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator+(const QValueType& left, const QValueType& right)
    {
        QValueType result(left);

        result += right;
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator+(const QValueType& left, const int right)
    {
        QValueType result(left);

        result.addInteger(right);
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator-(const QValueType& left, const QValueType& right)
    {
        QValueType result(left);

        result -= right;
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator-(const QValueType& left, const int right)
    {
        QValueType result(left);

        result.subtractInteger(right);
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator*(const QValueType& left, const QValueType& right)
    {
        QValueType result(left);

        result *= right;
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator*(const QValueType& left, const int right)
    {
        QValueType result(left);

        result *= right;
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator/(const QValueType& left, const QValueType& right)
    {
        QValueType result(left);

        result /= right;
        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, QValueType>::type operator/(const QValueType& left, const int right)
    {
        QValueType result(left);

        result /= right;

        return result;
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator>(const QValueType& left, const QValueType& right)
    {
        return (left.getValue() > right.getValue());
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator>(const QValueType& left, const int right)
    {
        return (left.compareInteger(right) > 0);
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator>=(const QValueType& left, const QValueType& right)
    {
        return (left.getValue() >= right.getValue());
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator>=(const QValueType& left, const int right)
    {
        return (left.compareInteger(right) >= 0);
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator<(const QValueType& left, const QValueType& right)
    {
        return (left.getValue() < right.getValue());
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator<(const QValueType& left, const int right)
    {
        return (left.compareInteger(right) < 0);
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator<=(const QValueType& left, const QValueType& right)
    {
        return (left.getValue() <= right.getValue());
    }

    template<typename QValueType>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value, bool>::type operator<=(const QValueType& left, const int right)
    {
        return (left.compareInteger(right) <= 0);
    }

    // q * 0.5 cut the 0.5 to the int 0. Say q * QValueType::fromReal(0.5).
    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, QValueType>::type operator+(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, QValueType>::type operator-(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, QValueType>::type operator*(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, QValueType>::type operator/(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, bool>::type operator>(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, bool>::type operator>=(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, bool>::type operator<(const QValueType&, const Real&) = delete;

    template<typename QValueType, typename Real>
    typename QValueOperatorEnableIf<IsQValue<QValueType>::value && is_floating_point<Real>::value, bool>::type operator<=(const QValueType&, const Real&) = delete;
}