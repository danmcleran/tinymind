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

#pragma once

#include "include/tinymind_platform.hpp"

#include <cstddef>

namespace tinymind {
    namespace detail {

        /**
         * The weights of a standalone layer (Conv1D, Conv2D, ...) and, for a
         * layer that trains, one gradient for each. Without training the
         * gradients take no memory.
         */
        template<typename ValueType, size_t Count, bool IsTrainable>
        struct LayerWeights
        {
            void clearGradient(const size_t index)
            {
                gradients[index] = ValueType(0);
            }

            ValueType weights[Count];
            ValueType gradients[Count];
        };

        template<typename ValueType, size_t Count>
        struct LayerWeights<ValueType, Count, false>
        {
            void clearGradient(const size_t)
            {
            }

            ValueType weights[Count];
        };

        /** A copy of the layer's input, as a base class: only the backward pass needs it. */
        template<typename ValueType, size_t Count, bool IsTrainable>
        struct LayerInput
        {
            void keepInput(ValueType const* const input)
            {
                for (size_t i = 0; i < Count; ++i)
                {
                    mInput[i] = input[i];
                }
            }

            ValueType mInput[Count];
        };

        template<typename ValueType, size_t Count>
        struct LayerInput<ValueType, Count, false>
        {
            void keepInput(ValueType const* const)
            {
            }
        };

    }
}
