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

#include "widearithmetic.hpp"

namespace tinymind {
    namespace detail
    {
        // Between two neighboring entries of a lookup table, where no
        // difference comes near the end of the format.
        template<typename T>
        T interpolateInTable(const T& x, const T& x0, const T& x1, const T& y0, const T& y1)
        {
            return y0 + ((y1 - y0) * ((x - x0) / (x1 - x0)));
        }

        template<typename T, bool IsFixedPoint = IsQValue<T>::value>
        struct LinearInterpolation
        {
            static T of(const T& x, const T& x0, const T& x1, const T& y0, const T& y1)
            {
                return interpolateInTable<T>(x, x0, x1, y0, y1);
            }
        };

        template<typename T>
        struct LinearInterpolation<T, true>
        {
            static T of(const T& x, const T& x0, const T& x1, const T& y0, const T& y1)
            {
                return Interpolation<T>::of(y0, y1, LimitedQuotient<T>::of(LimitedDifference<T>::of(x, x0), LimitedDifference<T>::of(x1, x0)));
            }
        };
    }

    // The line through (x0, y0) and (x1, y1) at x, or y0 if x0 is x1. In fixed
    // point the points can be anywhere in the format; a result or a distance
    // that does not fit becomes the nearest value the format has.
    template<typename T>
    T linearInterpolation(const T& x, const T& x0, const T& x1, const T& y0, const T& y1)
    {
        if(x1 == x0)
        {
            return y0;
        }

        return detail::LinearInterpolation<T>::of(x, x0, x1, y0, y1);
    }
}
