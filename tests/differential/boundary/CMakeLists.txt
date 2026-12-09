# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the boundary conditions.
target_sources(differential_objects PRIVATE
    bcfile_test.cpp
    bounpt_test.cpp
    initva_test.cpp
    rbfile_test.cpp
    respec_test.cpp
    snexti_test.cpp
    swanbndstruc_test.cpp
    swanbpntlist_test.cpp
    swbcpt_test.cpp
    swboun_test.cpp
    swinco_test.cpp
    swrbc_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_boundary)
# BCFILE fills a TYPE(BSPCDAT) node, which its test passes through a Fortran
# caller.
if(TARGET differential_fortran)
    target_sources(differential_fortran PRIVATE bcfile_wrapper.f90)
endif()
