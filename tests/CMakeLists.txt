# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

include(FetchContent)
include(GoogleTest)

FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
set(INSTALL_GTEST OFF)
FetchContent_MakeAvailable(googletest)

barracuda_strict_warnings()

if(BARRACUDA_CUDA)
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" expected_cuda_runtime "${CMAKE_CUDA_COMPILER_VERSION}")
else()
    set(expected_cuda_runtime "none (built without the CUDA backend)")
endif()

add_executable(unit_tests
    unit/app/cli_test.cpp
    unit/app/system_clock_test.cpp
    unit/fortran/array_test.cpp
    unit/fortran/character_test.cpp
    unit/fortran/concurrent_test.cpp
    unit/fortran/intrinsics_test.cpp
    unit/fortran/io_read_test.cpp
    unit/fortran/io_unformatted_test.cpp
    unit/fortran/io_write_test.cpp
    unit/fortran/stop_test.cpp
    unit/fortran/unported_test.cpp
    unit/mathlib/libm_test.cpp
    unit/mathlib/math_test.cpp)
# barracuda_libm puts the shim behind the C library's names, as in the
# reference; the tests reach libm.so.6's own functions through dlopen.
target_link_libraries(unit_tests PRIVATE barracuda_app barracuda_fortran barracuda_libm
    ${CMAKE_DL_LIBS} GTest::gtest_main)
if(BARRACUDA_CUDA)
    target_sources(unit_tests PRIVATE
        unit/backend/cuda/mdia_test.cpp unit/backend/cuda/ring_test.cpp
        unit/backend/cuda/runtime_test.cpp unit/backend/cuda/unsupported_test.cpp)
    target_compile_definitions(unit_tests PRIVATE
        "BARRACUDA_EXPECTED_CUDA_RUNTIME=\"${expected_cuda_runtime}\"")
    target_link_libraries(unit_tests PRIVATE barracuda_backend_cuda)
endif()
gtest_discover_tests(unit_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

# Runs the real bcuda executable, and bcuda's command line on files.
add_executable(integration_tests integration/cli_test.cpp)
target_compile_definitions(integration_tests PRIVATE
    "BCUDA_PATH=\"$<TARGET_FILE:bcuda>\""
    "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus\""
    "BARRACUDA_EXPECTED_CUDA_RUNTIME=\"${expected_cuda_runtime}\"")
target_link_libraries(integration_tests PRIVATE barracuda_app GTest::gtest_main)
add_dependencies(integration_tests bcuda)
gtest_discover_tests(integration_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS integration)

if(BARRACUDA_CUDA)
    # Need a GPU, so only the gpu test preset runs these. Their device code
    # calls math.hpp, which the device link resolves to
    # barracuda_mathlib_device, and the sweep's routines.
    add_executable(gpu_tests
        gpu/buffer_test.cu
        gpu/concurrent_test.cu
        gpu/conformance_test.cpp
        gpu/criterion_test.cpp
        gpu/cuda_backend_test.cpp
        gpu/device_count_test.cpp
        gpu/environment_test.cu
        gpu/fftpack_test.cu
        gpu/parity_flags_test.cu
        gpu/parity_flags_ops.cu
        gpu/swbidw_test.cu
        gpu/qcm_test.cu
        gpu/solmat_test.cu
        gpu/xnl_test.cu
        gpu/mathlib/binary32_test.cu
        gpu/mathlib/binary64_test.cu)
    # The differential tests' inputs of the sweep's routines, which the GPU's
    # tests of those routines share.
    target_include_directories(gpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
                                                 "${CMAKE_CURRENT_SOURCE_DIR}/differential")
    target_compile_definitions(gpu_tests PRIVATE
        "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus\"")
    target_link_libraries(gpu_tests PRIVATE
        barracuda_backend_cuda barracuda_backend_cpu barracuda_program barracuda_mathlib_device
        GTest::gtest_main)
    set_target_properties(gpu_tests PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    # The conformance cases on unstructured grids run in the mesh image.
    target_link_libraries(gpu_tests PRIVATE barracuda_cuda_mesh_image)
    # SOLMAT and the diagnostic image's ring, compiled as that image compiles
    # them, with BARRACUDA_DEVICE_DIAGNOSTICS, in a device image of their own,
    # for gpu/solmat_test.cu's stop with the ring attached.
    set(solmat_ring_sources
        "${PROJECT_SOURCE_DIR}/src/solver/solmat.cpp" "${PROJECT_SOURCE_DIR}/src/backend/cuda/ring.cu")
    set_source_files_properties(${solmat_ring_sources} PROPERTIES LANGUAGE CUDA)
    add_library(solmat_ring_objects OBJECT gpu/solmat_ring_image.cu ${solmat_ring_sources})
    target_include_directories(solmat_ring_objects PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_compile_definitions(solmat_ring_objects PRIVATE BARRACUDA_DEVICE_DIAGNOSTICS)
    set_target_properties(solmat_ring_objects PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_FATBIN_COMPILATION ON)
    barracuda_device_image(solmat_ring solmat_ring_objects barracuda_mathlib_device)
    target_link_libraries(gpu_tests PRIVATE barracuda_cuda_solmat_ring_image)
    gtest_discover_tests(gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)
    if(BARRACUDA_DIAGNOSTIC_IMAGE)
        # The corpus again, with the CUDA backend's diagnostic device image.
        target_link_libraries(gpu_tests PRIVATE barracuda_cuda_diagnostic_image
            barracuda_cuda_mesh_diagnostic_image)
        gtest_discover_tests(gpu_tests DISCOVERY_MODE PRE_TEST
            TEST_FILTER "Corpus/Conformance.*"
            TEST_PREFIX "DiagnosticImage."
            PROPERTIES LABELS gpu ENVIRONMENT "BARRACUDA_CONFORMANCE_IMAGE=diagnostic")
        # And with its serial mode, which runs a sweep's points one at a time,
        # on the transects, on the cases whose sweeps write, which only it
        # runs, and on the split sweep's: it skips the others, on which it
        # takes minutes.
        gtest_discover_tests(gpu_tests DISCOVERY_MODE PRE_TEST
            TEST_FILTER "Corpus/Conformance.*"
            TEST_PREFIX "SerialImage."
            PROPERTIES LABELS gpu ENVIRONMENT "BARRACUDA_CONFORMANCE_IMAGE=serial")
    endif()

    # bcuda itself on the GPU, in a program of its own without device code, so
    # that building it rebuilds bcuda and gpu_tests' device link doesn't wait
    # for bcuda's.
    add_executable(gpu_bcuda_tests gpu/bcuda_test.cpp)
    target_compile_definitions(gpu_bcuda_tests PRIVATE
        "BCUDA_PATH=\"$<TARGET_FILE:bcuda>\""
        "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus\"")
    add_dependencies(gpu_bcuda_tests bcuda)
    target_include_directories(gpu_bcuda_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(gpu_bcuda_tests PRIVATE GTest::gtest_main)
    gtest_discover_tests(gpu_bcuda_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)

    # Host code must keep calling barracuda_mathlib's functions, so the device
    # library may define none of their host symbols. Needs no GPU.
    add_test(NAME MathShim.DeviceLibraryRedefinesNoHostSymbol
        COMMAND "${CMAKE_COMMAND}"
            "-DNM=${CMAKE_NM}"
            "-DHOST=$<TARGET_FILE:barracuda_mathlib>"
            "-DDEVICE=$<TARGET_FILE:barracuda_mathlib_device>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/integration/device_math_symbols.cmake")
    set_tests_properties(MathShim.DeviceLibraryRedefinesNoHostSymbol PROPERTIES LABELS integration)
endif()

# Compares ported code with the reference SWAN's own routines and state. The
# tests run only with the reference build (BARRACUDA_SWAN_SOURCE_DIR).
add_subdirectory(differential)
