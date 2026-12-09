# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.28)
project(BarraCUDA
    VERSION 0.0.0
    DESCRIPTION "CUDA port of SWAN 41.51 with bitwise parity"
    LANGUAGES C CXX)

option(BARRACUDA_CUDA "Build the CUDA backend (needs the cuda component)" OFF)
option(BARRACUDA_DIAGNOSTIC_IMAGE
    "With BARRACUDA_CUDA, build the CUDA backend's diagnostic device image" ON)
option(BARRACUDA_CUDA_COVERAGE
    "With BARRACUDA_CUDA, instrument the host code of the CUDA files for gcov" OFF)
option(BARRACUDA_NETCDF
    "Write NetCDF files for output names with .nc in them, as SWAN built with -netcdf does"
    OFF)
option(BUILD_TESTING "Build the tests" ON)
option(BARRACUDA_REVERSED_CONCURRENT
    "Run each DO CONCURRENT loop on the host from its last iteration to its first" OFF)
set(BARRACUDA_SWAN_SOURCE_DIR "" CACHE PATH
    "Extracted SWAN 41.51 sources; when set, builds the reference SWAN and the parity tests")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

if(BARRACUDA_CUDA)
    # nvcc compiles host code with the same g++ as everything else.
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    # Device code links with link-time optimisation: each CUDA translation
    # unit keeps NVVM's intermediate code (lto_NN), and each executable's
    # device link compiles its device code as a whole, which inlines the
    # sweep's calls between translation units. These are the flags that
    # CMake's INTERPROCEDURAL_OPTIMIZATION gives for CMAKE_CUDA_ARCHITECTURES,
    # without the host's -flto that it adds too. nvcc refuses -dlto beside
    # CMake's own architecture flags, so these replace them.
    set(architectures "${CMAKE_CUDA_ARCHITECTURES}")
    if(architectures STREQUAL "native")
        set(architectures "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    endif()
    set(device_code "")
    set(device_link_code "")
    foreach(architecture IN LISTS architectures)
        if(NOT architecture MATCHES "^([0-9]+)(-real|-virtual)?$")
            message(FATAL_ERROR "Unsupported CUDA architecture: ${architecture}")
        endif()
        set(generate "--generate-code=arch=compute_${CMAKE_MATCH_1}$<COMMA>code=")
        if(NOT CMAKE_MATCH_2 STREQUAL "-real")
            list(APPEND device_code "${generate}compute_${CMAKE_MATCH_1}")
            list(APPEND device_link_code "${generate}compute_${CMAKE_MATCH_1}")
        endif()
        if(NOT CMAKE_MATCH_2 STREQUAL "-virtual")
            list(APPEND device_code "${generate}lto_${CMAKE_MATCH_1}")
            list(APPEND device_link_code "${generate}sm_${CMAKE_MATCH_1}")
        endif()
    endforeach()
    set(CMAKE_CUDA_ARCHITECTURES OFF)
    # A device link with -dlto takes gigabytes of memory, so Ninja runs one
    # link at a time, device links included; src/backend/cuda puts the device
    # images' in the same pool.
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS link=1)
    set(CMAKE_JOB_POOL_LINK link)
    # The programs carry the CUDA backend's device images in assembler files
    # (src/backend/cuda).
    enable_language(ASM)
endif()

# The parity contract in AGENTS.md, for every target including the tests and
# GoogleTest: each operation rounds separately, with no FMA contraction and no
# fast-math, and device code keeps IEEE division, square root and subnormals.
add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off;-fno-fast-math>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-prec-div=true;-prec-sqrt=true;-ftz=false;-Xcompiler=-ffp-contract=off,-fno-fast-math>"
    # Device code may call constexpr standard library functions, such as
    # std::array's subscripts.
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
if(BARRACUDA_CUDA)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:${device_code}>")
    # The device link's optimiser fuses a multiply and an add into an FMA,
    # across translation units too, unless told -fma=0: nvcc passes it none
    # of the flags above. tests/gpu/parity_flags_test.cu checks it.
    add_link_options("$<DEVICE_LINK:-dlto;${device_link_code};-Xnvlink=-Xnvvm=-fma=0>")
    # gcov through nvcc's host pass, for the cuda coverage gate (the
    # cuda-coverage preset). Not in CMAKE_CUDA_FLAGS: CMake's own CUDA probes
    # would be instrumented too, and their notes and counts name host sources
    # that nvcc has deleted, which stops gcovr. Device code compiles without
    # assertions (cmake/device_ndebug.h).
    if(BARRACUDA_CUDA_COVERAGE)
        add_compile_options(
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=--coverage>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${PROJECT_SOURCE_DIR}/cmake/device_ndebug.h>")
    endif()
endif()

# A test build: the host runs each DO CONCURRENT loop backwards
# (fortran/concurrent.hpp), so that the tests find a loop whose iterations
# depend on each other's order.
if(BARRACUDA_REVERSED_CONCURRENT)
    add_compile_definitions("$<$<COMPILE_LANGUAGE:CXX,CUDA>:BARRACUDA_REVERSED_CONCURRENT>")
endif()

# Turns on our warnings, as errors, for the targets the calling directory
# defines after the call. src/ and tests/ call it; GoogleTest, which tests/
# adds first, builds without it. -Wdouble-promotion and -Wfloat-conversion
# report implicit precision changes, which ported code must spell out as
# gfortran performs them. nvcc's generated line directives trip -Wpedantic,
# so CUDA host code goes without it.
macro(barracuda_strict_warnings)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wformat=2;-Wsuggest-override;-Wdouble-promotion;-Wfloat-conversion>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wshadow,-Wformat=2,-Wsuggest-override,-Wdouble-promotion,-Wfloat-conversion>")
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
endmacro()

if(BARRACUDA_NETCDF)
    # The NetCDF C library, which the reference's NetCDF Fortran library calls.
    find_package(netCDF REQUIRED CONFIG)
    # Ported code follows SWAN's !NCF lines where this is defined, and its
    # !NNCF lines where it isn't (docs/DEVELOPING.md).
    add_compile_definitions(BARRACUDA_NETCDF)
endif()

if(BARRACUDA_SWAN_SOURCE_DIR)
    include(cmake/SwanReference.cmake)
endif()

add_subdirectory(src)
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
