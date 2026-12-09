# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The correctly rounded math shim. Ported code calls it through math.hpp, and
# the reference SWAN through the C library's names, which libm.cpp defines.

# CORE-MATH's functions, compiled from the pristine sources in
# third_party/core-math.
set(core_math "${PROJECT_SOURCE_DIR}/third_party/core-math/src")
set(core_math_functions
    binary32/acos/acosf.c
    binary32/asin/asinf.c
    binary32/atan/atanf.c
    binary32/atan2/atan2f.c
    binary32/cos/cosf.c
    binary32/cosh/coshf.c
    binary32/exp/expf.c
    binary32/log/logf.c
    binary32/log10/log10f.c
    binary32/pow/powf.c
    binary32/sin/sinf.c
    binary32/sinh/sinhf.c
    binary32/tan/tanf.c
    binary32/tanh/tanhf.c
    binary64/atan2/atan2.c
    binary64/cos/cos.c
    binary64/hypot/hypot.c
    binary64/log/log.c
    binary64/pow/pow.c
    binary64/sin/sin.c)
list(TRANSFORM core_math_functions PREPEND "${core_math}/" OUTPUT_VARIABLE host_sources)
add_library(barracuda_mathlib STATIC ${host_sources})
target_include_directories(barracuda_mathlib PUBLIC "${PROJECT_SOURCE_DIR}/src")
# CORE-MATH's own flags for GCC, -frounding-math and -fsignaling-nans, which
# its code assumes, plus the parity contract's. The reference runs this code,
# so like the reference it builds at one optimisation level whatever the build
# type; correct rounding makes its results the same at any level. Warnings in
# upstream code are not errors here.
target_compile_options(barracuda_mathlib PRIVATE
    -O2 -frounding-math -fsignaling-nans -ffp-contract=off -fno-fast-math)
set_target_properties(barracuda_mathlib PROPERTIES
    C_STANDARD 11
    C_EXTENSIONS ON
    COMPILE_WARNING_AS_ERROR OFF)

# The C library's names, for the reference: cmake/SwanReference.cmake links
# this ahead of libm.
add_library(barracuda_libm STATIC libm.cpp)
target_link_libraries(barracuda_libm PUBLIC barracuda_mathlib)

if(BARRACUDA_CUDA)
    # The same functions for device code. nvcc compiles copies of the sources
    # that the build patches with core_math_device.patch, which says why each
    # change is needed, so the vendored files stay as upstream wrote them. Git
    # applies the patch: GIT_CEILING_DIRECTORIES stops it looking for a
    # repository, so it works as a plain patch tool.
    find_package(Git REQUIRED)
    set(core_math_headers
        binary64/atan2/tint.h
        binary64/log/dint.h
        binary64/pow/dint.h
        binary64/pow/pow.h
        binary64/pow/qint.h)
    set(device_copy "${CMAKE_CURRENT_BINARY_DIR}/core-math-device")
    list(TRANSFORM core_math_functions PREPEND "${device_copy}/" OUTPUT_VARIABLE device_sources)
    list(TRANSFORM core_math_headers PREPEND "${device_copy}/" OUTPUT_VARIABLE device_headers)
    list(TRANSFORM core_math_headers PREPEND "${core_math}/" OUTPUT_VARIABLE host_headers)
    cmake_path(GET CMAKE_CURRENT_BINARY_DIR PARENT_PATH ceiling)
    add_custom_command(
        OUTPUT ${device_sources} ${device_headers}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${device_copy}"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${core_math}" "${device_copy}"
        COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${ceiling}"
            "${GIT_EXECUTABLE}" apply --whitespace=nowarn --directory=core-math-device
            "${CMAKE_CURRENT_SOURCE_DIR}/core_math_device.patch"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        DEPENDS ${host_sources} ${host_headers} core_math_device.patch
        COMMENT "Patching CORE-MATH for the device"
        VERBATIM)

    # Device code that calls math.hpp links this and resolves CORE-MATH's
    # functions at device link time, so its own target compiles relocatable
    # device code too (CUDA_SEPARABLE_COMPILATION). Host code still gets
    # barracuda_mathlib's. CORE-MATH's GCC flags have nothing to act on here:
    # every operation on the device rounds to nearest, as the host's do, and
    # none raises an exception flag, so the parity flags are all nvcc needs.
    add_library(barracuda_mathlib_device STATIC ${device_sources})
    set_source_files_properties(${device_sources} PROPERTIES LANGUAGE CUDA)
    target_link_libraries(barracuda_mathlib_device PUBLIC barracuda_mathlib)
    # C++ compilers warn about C in CORE-MATH that compiles to the same code
    # here: a string literal followed by a format macro in its debugging
    # printers, #pragma STDC FENV_ACCESS, a compound assignment to a volatile
    # (#3012), a float literal with more digits than a float holds (#1046),
    # and a product that underflows on purpose (#222).
    target_compile_options(barracuda_mathlib_device PRIVATE
        -Xcompiler=-Wno-literal-suffix,-Wno-unknown-pragmas
        -diag-suppress=1046,222,3012)
    set_target_properties(barracuda_mathlib_device PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        COMPILE_WARNING_AS_ERROR OFF)
endif()
