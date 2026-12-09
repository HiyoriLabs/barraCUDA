# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Fails if barracuda_mathlib_device defines a host symbol that
# barracuda_mathlib defines too. nvcc gives each device function a host stub
# of its name, so a device copy of CORE-MATH with C linkage would define the
# C name of a host function, and the host linker could bind host code to the
# stub. CTest runs this as `cmake -P` (see tests/CMakeLists.txt) with:
#
#   NM      nm from binutils
#   HOST    libbarracuda_mathlib.a, CORE-MATH's functions for the host
#   DEVICE  libbarracuda_mathlib_device.a, the same functions for the device

cmake_minimum_required(VERSION 3.28)

function(defined out library)
    execute_process(
        COMMAND "${NM}" --defined-only --extern-only --format=just-symbols "${library}"
        OUTPUT_VARIABLE listing
        RESULT_VARIABLE status
        ERROR_VARIABLE errors)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "${NM} ${library} failed: ${errors}")
    endif()
    string(REPLACE "\n" ";" names "${listing}")
    # Drop an archive's member headers and blank lines.
    list(FILTER names EXCLUDE REGEX "(^$|:$)")
    set(${out} "${names}" PARENT_SCOPE)
endfunction()

defined(host "${HOST}")
defined(device "${DEVICE}")
if(NOT "cr_cosf" IN_LIST host)
    message(FATAL_ERROR "${HOST} does not define cr_cosf: the check cannot see its symbols")
endif()

set(both "")
foreach(name IN LISTS device)
    if(name IN_LIST host)
        list(APPEND both "${name}")
    endif()
endforeach()
if(both)
    message(FATAL_ERROR "${DEVICE} defines host symbols that ${HOST} defines: ${both}")
endif()
