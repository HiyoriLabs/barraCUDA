# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(differential_objects PRIVATE correct_rounding_test.cpp)

if(TARGET differential_fortran)
    # Compiled with the reference's flags: gfortran folds the oracle's results
    # with MPFR, and its ref_ functions call libm's names as SWAN does.
    target_sources(differential_fortran PRIVATE oracle.f90)

    # Every port library under src/, for check_symbols.cmake's check that none
    # bypasses math.hpp. The shim's own libraries are not port code.
    set(port_libraries "")
    get_property(areas DIRECTORY "${PROJECT_SOURCE_DIR}/src" PROPERTY SUBDIRECTORIES)
    foreach(area IN LISTS areas)
        get_property(targets DIRECTORY "${area}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(target IN LISTS targets)
            get_target_property(type ${target} TYPE)
            if(type STREQUAL "STATIC_LIBRARY" AND NOT target MATCHES "^barracuda_(mathlib|libm)$")
                list(APPEND port_libraries "$<TARGET_FILE:${target}>")
            endif()
        endforeach()
    endforeach()
    string(JOIN "," port_libraries ${port_libraries})
    execute_process(
        COMMAND "${CMAKE_C_COMPILER}" -print-file-name=libm.so.6
        OUTPUT_VARIABLE libm
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    add_test(NAME MathShim.ServesEveryMathCallOfTheReference
        COMMAND "${CMAKE_COMMAND}"
            "-DNM=${CMAKE_NM}"
            "-DLIBM=${libm}"
            "-DREFERENCE=$<TARGET_FILE:swan_ref>"
            "-DPROGRAM=$<TARGET_FILE:swan-ref>"
            "-DSHIM=$<TARGET_FILE:barracuda_libm>"
            "-DPORT=${port_libraries}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake")
    set_tests_properties(MathShim.ServesEveryMathCallOfTheReference PROPERTIES LABELS differential)
endif()
