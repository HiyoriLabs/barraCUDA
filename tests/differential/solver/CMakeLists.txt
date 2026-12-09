# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the iteration machinery.
target_sources(differential_objects PRIVATE
    hjlim_test.cpp
    init_constants_test.cpp
    insac_test.cpp
    philim_test.cpp
    rescale_test.cpp
    saccur_test.cpp
    solmat_test.cpp
    solmt1_test.cpp
    solpre_test.cpp
    source_test.cpp
    swacc_test.cpp
    swanconvaccur_test.cpp
    swanconvstopc_test.cpp
    swanvertlist_test.cpp
    swmtlb_test.cpp
    swompu_test.cpp
    swprset_test.cpp
    swsip_test.cpp
    swstpc_test.cpp
    vertex_levels_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_solver)

# SWCOMP's test is an executable of its own, swcomp_tests, because it wraps
# the reference's SWCOMP.
add_library(swcomp_test_objects OBJECT swcomp_test.cpp)
target_include_directories(swcomp_test_objects PRIVATE "${PROJECT_SOURCE_DIR}/tests/differential")
target_compile_definitions(swcomp_test_objects PRIVATE
    "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus/synthetic\"")
target_link_libraries(swcomp_test_objects PRIVATE
    barracuda_backend_cpu barracuda_solver barracuda_fortran barracuda_model GTest::gtest)

# SwanCompUnstruc's test is an executable of its own, swancompunstruc_tests,
# because it wraps the reference's SwanCompUnstruc.
add_library(swancompunstruc_test_objects OBJECT swancompunstruc_test.cpp)
target_include_directories(swancompunstruc_test_objects PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/differential")
target_compile_definitions(swancompunstruc_test_objects PRIVATE
    "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus/unstructured\"")
target_link_libraries(swancompunstruc_test_objects PRIVATE
    barracuda_backend_cpu barracuda_solver barracuda_fortran barracuda_model GTest::gtest)

# The oracle's test is an executable of its own, oracle_tests, because it
# wraps the oracle's SWCOMP and implements the oracle's hooks.
add_library(oracle_test_objects OBJECT oracle_test.cpp ../support/oracle.cpp)
target_include_directories(oracle_test_objects PRIVATE "${PROJECT_SOURCE_DIR}/tests/differential")
target_compile_definitions(oracle_test_objects PRIVATE
    "BARRACUDA_CORPUS_DIR=\"${PROJECT_SOURCE_DIR}/tests/corpus\"")
target_link_libraries(oracle_test_objects PRIVATE
    barracuda_backend_cpu barracuda_solver barracuda_fortran barracuda_model GTest::gtest)
