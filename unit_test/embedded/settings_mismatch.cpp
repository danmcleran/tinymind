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

// Two source files of one program that were built with different settings must
// not link (cpp/qaffine.hpp). settings_mismatch in the Makefile next to this
// file compiles this one as both files, with and without SETTINGS_MAIN.

#include "qaffine.hpp"

int rescaled(const int value);

#ifdef SETTINGS_MAIN
int main()
{
    return (rescaled(6) == tinymind::multiplyByQuantizedMultiplier(6, 1 << 30, 0)) ? 0 : 1;
}
#else
int rescaled(const int value)
{
    return tinymind::multiplyByQuantizedMultiplier(value, 1 << 30, 0);
}
#endif
