# Copyright (c) 2026 Dan McLeran
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# A project that uses tinymind the two ways CMake offers, for CI:
#
#   -DTINYMIND_FROM=subdirectory  add_subdirectory() on this checkout (the
#                                 path FetchContent_MakeAvailable takes too)
#   -DTINYMIND_FROM=package       find_package(tinymind) on an installed copy
#                                 (installed with
#                                 -DTINYMIND_LOOKUP_TABLES=TINYMIND_USE_TANH_8_8)
#
# It runs the shared self-test (packaging/selftest) and checks that the
# lookup table tinymind::lookup_tables was asked for is compiled and linked.
# It also checks that every header can be included as <tinymind/name.hpp>,
# and, with -DTINYMIND_FLAT_HEADERS=OFF, that none can be included without the
# directory. The self-test is left out then: its generated model includes the
# headers by their plain names.

cmake_minimum_required(VERSION 3.14)
project(tinymind_consumer LANGUAGES CXX)

set(TINYMIND_FROM "subdirectory" CACHE STRING "subdirectory or package")
if(TINYMIND_FROM STREQUAL "subdirectory")
    set(TINYMIND_LOOKUP_TABLES "TINYMIND_USE_TANH_8_8" CACHE STRING "" FORCE)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. tinymind)
elseif(TINYMIND_FROM STREQUAL "package")
    find_package(tinymind 29.6 REQUIRED)
else()
    message(FATAL_ERROR "TINYMIND_FROM must be subdirectory or package, not ${TINYMIND_FROM}")
endif()

option(TINYMIND_FLAT_HEADERS "Whether tinymind was configured with its headers' plain names" ON)

# One check per header of src/tinymind, which the metadata job keeps equal to
# the headers of cpp/ and cpp/include/.
file(GLOB forwarders RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/tinymind
     ${CMAKE_CURRENT_SOURCE_DIR}/../../src/tinymind/*.hpp)
list(LENGTH forwarders forwarder_count)
if(forwarder_count LESS 100)
    message(FATAL_ERROR "found only ${forwarder_count} headers in src/tinymind")
endif()
set(checks "")
foreach(header IN LISTS forwarders)
    string(APPEND checks "#if !__has_include(<tinymind/${header}>)\n#error \"no <tinymind/${header}>\"\n#endif\n")
    if(NOT TINYMIND_FLAT_HEADERS)
        string(APPEND checks "#if __has_include(\"${header}\")\n#error \"${header} is on the include path\"\n#endif\n")
    endif()
endforeach()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/check_headers.hpp "${checks}")

add_executable(tinymind_prefix prefix.cpp)
target_include_directories(tinymind_prefix PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(tinymind_prefix PRIVATE TINYMIND_ENABLE_QUANTIZATION=1)
target_compile_options(tinymind_prefix PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_link_libraries(tinymind_prefix PRIVATE tinymind::tinymind)

enable_testing()
add_test(NAME tinymind_prefix COMMAND tinymind_prefix)
if(NOT TINYMIND_FLAT_HEADERS)
    return()
endif()

add_executable(tinymind_consumer main.cpp)
target_include_directories(tinymind_consumer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../selftest)
target_compile_definitions(tinymind_consumer PRIVATE TINYMIND_ENABLE_QUANTIZATION=1)
target_compile_options(tinymind_consumer PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_link_libraries(tinymind_consumer PRIVATE tinymind::tinymind tinymind::lookup_tables)

add_test(NAME tinymind_selftest COMMAND tinymind_consumer)
