# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Fails unless the math shim serves every math-library call of the reference.
# CTest runs it as `cmake -P` (see CMakeLists.txt here) with:
#
#   NM         nm from binutils
#   LIBM       the libm.so.6 the reference would otherwise link
#   REFERENCE  libswan_ref.a, every SWAN program unit but PROGRAM SWAN
#   PROGRAM    the linked swan-ref
#   SHIM       libbarracuda_libm.a, the C library's names that the shim serves
#   PORT       the port's libraries, ','-separated
#
# It checks that:
#
# 1. the shim defines every libm function that the reference's objects call;
# 2. swan-ref imports none of those from a shared library, so the link really
#    bound them to the shim;
# 3. no port library calls one of them by its C library name, bypassing
#    math.hpp, which a program without the shim would serve from libm.

cmake_minimum_required(VERSION 3.28)

function(symbols out file)
    execute_process(
        COMMAND "${NM}" ${ARGN} --format=just-symbols "${file}"
        OUTPUT_VARIABLE listing
        RESULT_VARIABLE status
        ERROR_VARIABLE errors)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "${NM} ${ARGN} ${file} failed: ${errors}")
    endif()
    string(REPLACE "\n" ";" lines "${listing}")
    set(names "")
    foreach(line IN LISTS lines)
        # Skip an archive's member headers and blank lines, and drop symbol versions.
        if(line STREQUAL "" OR line MATCHES ":$")
            continue()
        endif()
        string(REGEX REPLACE "@.*$" "" line "${line}")
        list(APPEND names "${line}")
    endforeach()
    list(REMOVE_DUPLICATES names)
    set(${out} "${names}" PARENT_SCOPE)
endfunction()

function(intersect out a b)
    set(both "")
    foreach(name IN LISTS ${a})
        if(name IN_LIST ${b})
            list(APPEND both "${name}")
        endif()
    endforeach()
    set(${out} "${both}" PARENT_SCOPE)
endfunction()

symbols(libm "${LIBM}" --dynamic --defined-only)
symbols(called "${REFERENCE}" --undefined-only)
symbols(served "${SHIM}" --defined-only)
intersect(math called libm)
if(NOT math)
    message(FATAL_ERROR "${REFERENCE} calls no function of ${LIBM}: the check cannot see its calls")
endif()
list(SORT math)
message(STATUS "The reference calls these functions of libm: ${math}")

set(missing "")
foreach(name IN LISTS math)
    if(NOT name IN_LIST served)
        list(APPEND missing "${name}")
    endif()
endforeach()
if(missing)
    message(FATAL_ERROR "The math shim does not serve these functions that the reference calls: "
        "${missing}. Add them to src/mathlib/libm.cpp.")
endif()

symbols(imported "${PROGRAM}" --dynamic --undefined-only)
intersect(leaked imported math)
if(leaked)
    message(FATAL_ERROR "${PROGRAM} still takes these from a shared library: ${leaked}")
endif()

string(REPLACE "," ";" port "${PORT}")
foreach(library IN LISTS port)
    symbols(port_calls "${library}" --undefined-only)
    intersect(bypass port_calls served)
    if(bypass)
        message(FATAL_ERROR "${library} calls ${bypass} by the C library's name. "
            "Ported code must call these through src/mathlib/math.hpp.")
    endif()
endforeach()
