/**
* Copyright (c) 2027 Dan McLeran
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

// An activation whose lookup table was not compiled in must be refused with a
// message that names the macro to define, not with "no type named
// TanhTableType". LUT_BAD selects the activation; lut_static_regressions in
// the Makefile next to this file compiles each one.

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "lookupFunctions.hpp"

typedef tinymind::QValue<8, 8, true> ValueType;

ValueType activate(const ValueType& x)
{
#if !defined(LUT_BAD)
    return tinymind::ReluActivationPolicy<ValueType>::activationFunction(x);
#elif LUT_BAD == 1
    return tinymind::TanhActivationPolicy<ValueType>::activationFunction(x);
#elif LUT_BAD == 2
    return tinymind::SigmoidActivationPolicy<ValueType>::activationFunction(x);
#elif LUT_BAD == 3
    return tinymind::EluActivationPolicy<ValueType>::activationFunction(x);
#elif LUT_BAD == 4
    return tinymind::LogLookup<ValueType>::log(x);
#elif LUT_BAD == 5
    return tinymind::TrigLookup<ValueType>::sin(x);
#elif LUT_BAD == 6
    return tinymind::TrigLookup<ValueType>::cos(x);
#endif
}
