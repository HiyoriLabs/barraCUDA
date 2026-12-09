# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Differential tests run ported C++ and the reference SWAN side by side in
# one process and compare the results bit for bit.

# Their C++ compiles in every build, so the debug build and clang-tidy check
# it. Linking and running the tests needs the reference SWAN.
#
# The bridges to the reference's module state and I/O, which every
# differential test executable links.
add_library(differential_support OBJECT
    support/grid_bridge.cpp
    support/lists_bridge.cpp
    support/modules_bridge.cpp
    support/snapshots.cpp
    support/xnl_bridge.cpp)
target_include_directories(differential_support PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(differential_support PRIVATE barracuda_fortran barracuda_model)

add_library(differential_objects OBJECT
    support/corpus.cpp
    support/modules_bridge_test.cpp
    support/reference_malloc.cpp
    support/reference_stack_test.cpp
    support/snapshots_test.cpp)
target_include_directories(differential_objects PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(differential_objects PRIVATE barracuda_fortran barracuda_model GTest::gtest)
# The synthetic corpus, whose command files and data the tests read.
target_compile_definitions(differential_objects PRIVATE
    "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus/synthetic\"")
# Coverage and the sanitizers instrument the port, which changes how GCC
# compiles its statements: where two NaNs meet in a sum, the port can keep the
# other one.
if(CMAKE_CXX_FLAGS MATCHES "--coverage|-fsanitize")
    target_compile_definitions(differential_objects PRIVATE BARRACUDA_INSTRUMENTED)
endif()

if(TARGET swan_ref)
    # Fortran expressions the port must reproduce, compiled with swan_ref's
    # flags so they round exactly as SWAN's own code does. One CASE per
    # constant exponent, because the compiler treats each constant differently.
    set(power_cases "")
    foreach(n RANGE -16 64)
        string(APPEND power_cases "        case (${n})\n            r = x**(${n})\n")
    endforeach()
    configure_file(support/expressions.f90.in expressions.f90 @ONLY)

    add_library(differential_fortran STATIC
        "${CMAKE_CURRENT_BINARY_DIR}/expressions.f90"
        support/grid_bridge.f90
        support/lists_bridge.f90
        support/probe.f90)
    target_compile_options(differential_fortran PRIVATE ${swan_options})
    target_include_directories(differential_fortran PRIVATE "${PROJECT_BINARY_DIR}/swan-modules")
    set_target_properties(differential_fortran PROPERTIES
        Fortran_PREPROCESS OFF
        Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules")
    target_link_libraries(differential_fortran PUBLIC swan_ref)
endif()

# Each area lists its own tests, and any Fortran helpers they need when
# differential_fortran exists.
foreach(area IN ITEMS fortran command kinematics numerics physics service solver grid
                     output input boundary mathlib program)
    add_subdirectory(${area})
endforeach()

if(NOT TARGET swan_ref)
    return()
endif()

add_executable(differential_tests)
target_link_libraries(differential_tests PRIVATE
    differential_objects differential_support differential_fortran GTest::gtest_main)
# SWAN reads the wall clock with DATE_AND_TIME; command/reference_clock.cpp
# stands in front of libgfortran's so tests can set the time SWAN reads.
target_link_options(differential_tests PRIVATE "LINKER:--wrap=_gfortran_date_and_time")
# support/reference_stack_test.cpp fills the stack after each WRITE that the
# reference makes. Unless a test asks for that, the wrapper only calls
# libgfortran's own.
target_link_options(differential_tests PRIVATE "LINKER:--wrap=_gfortran_st_write_done")
# support/reference_malloc.cpp zeroes the memory that malloc returns while a
# test asks for it, so that the reference's ALLOCATE starts its arrays at zero
# as the port does.
target_link_options(differential_tests PRIVATE "LINKER:--wrap=malloc")
gtest_discover_tests(differential_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

# SWCOMP's test runs SWMAIN and compares the port with the reference at
# SWMAIN's call of SWCOMP, which --wrap routes through the test.
add_executable(swcomp_tests)
target_link_libraries(swcomp_tests PRIVATE
    swcomp_test_objects differential_support differential_fortran GTest::gtest_main)
target_link_options(swcomp_tests PRIVATE "LINKER:--wrap=swcomp_")
gtest_discover_tests(swcomp_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

# SwanCompUnstruc's test does the same at SWMAIN's call of SwanCompUnstruc,
# on the unstructured corpus.
add_executable(swancompunstruc_tests)
target_link_libraries(swancompunstruc_tests PRIVATE
    swancompunstruc_test_objects differential_support differential_fortran GTest::gtest_main)
target_link_options(swancompunstruc_tests PRIVATE "LINKER:--wrap=swancompunstruc_")
# Its SWREAD scrubs the components of the lists that SWAN leaves undefined
# (command/swread_scrub.f90), so that the state at that call can load.
target_link_options(swancompunstruc_tests PRIVATE "LINKER:--wrap=swread_")
gtest_discover_tests(swancompunstruc_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

# The oracle's test runs SWMAIN with the oracle's SWCOMP, whose object comes
# ahead of swan_ref, so that it replaces the reference's. --wrap routes
# SWMAIN's calls of SWCOMP through the test, which compares the port with
# the oracle moment by moment.
add_executable(oracle_tests $<TARGET_OBJECTS:swan_oracle>)
target_link_libraries(oracle_tests PRIVATE
    oracle_test_objects differential_support differential_fortran GTest::gtest_main)
target_link_options(oracle_tests PRIVATE "LINKER:--wrap=swcomp_")
gtest_discover_tests(oracle_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)
