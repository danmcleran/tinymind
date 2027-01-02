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

// ValueConverter from a real value to a fixed-point one, as used for loaded
// and initial weights: a value past the format gives its nearest end, and one
// inside it is rounded to nearest, with ties away from zero. Included by
// nn_unit_test.cpp inside its test suite.

namespace value_converter_range_test
{
    template<typename Real, typename Q>
    void check()
    {
        typedef tinymind::ValueConverter<Real, Q> Converter;
        typedef typename Q::FullWidthValueType Raw;
        const Raw largest = Q::QFormatMaxValue();
        const Raw smallest = Q::QFormatMinValue();
        const Real end = static_cast<Real>(1ULL << (Q::NumberOfFixedBits - (Q::IsSigned ? 1u : 0u)));
        const Real one = static_cast<Real>(1ULL << Q::NumberOfFractionalBits);
        const Real above[3] = {end, end * 3, std::numeric_limits<Real>::infinity()};
        for (std::size_t i = 0; i < 3; ++i)
        {
            BOOST_TEST((Converter::convertToDestinationType(above[i]).getValue() == largest));
            BOOST_TEST((Converter::convertToDestinationType(-above[i]).getValue() == smallest));
        }
        BOOST_TEST((Converter::convertToDestinationType(std::numeric_limits<Real>::quiet_NaN()).getValue() == 0));
        BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(1.25) / one).getValue() == 1));
        BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(1.5) / one).getValue() == 2));
        BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(1.75) / one).getValue() == 2));
        BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(0.25) / one).getValue() == 0));
        BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(3.0)).getValue() == static_cast<Raw>(3 * one)));
        if (Q::IsSigned)
        {
            BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(-1.25) / one).getValue() == static_cast<Raw>(-1)));
            BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(-1.5) / one).getValue() == static_cast<Raw>(-2)));
            BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(-1.75) / one).getValue() == static_cast<Raw>(-2)));
            BOOST_TEST((Converter::convertToDestinationType(static_cast<Real>(-3.25)).getValue() == static_cast<Raw>(static_cast<Real>(-3.25) * one)));
        }
    }

    template<typename Q>
    void checkBoth()
    {
        check<double, Q>();
        check<float, Q>();
    }
}

BOOST_AUTO_TEST_CASE(value_converter_limits_to_the_format)
{
    using namespace value_converter_range_test;
    checkBoth<tinymind::QValue<8, 8, true> >();
    checkBoth<tinymind::QValue<8, 8, false> >();
    checkBoth<tinymind::QValue<4, 12, true> >();
    checkBoth<tinymind::QValue<16, 16, true> >();
    checkBoth<tinymind::QValue<16, 16, false> >();
    checkBoth<tinymind::QValue<24, 8, true> >();
    checkBoth<tinymind::QValue<32, 32, true> >();
    checkBoth<tinymind::QValue<32, 32, false> >();
}
