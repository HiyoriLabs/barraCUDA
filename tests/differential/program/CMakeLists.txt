# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the program shell.
target_sources(differential_objects PRIVATE
    corpus.cpp
    delete_test.cpp
    errchk_test.cpp
    lists.cpp
    program_test.cpp
    qc_hooks_test.cpp
    swclme_test.cpp
    swexitmpi_test.cpp
    swinitmpi_test.cpp
    xnl_hooks_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_program barracuda_backend_cpu)

# DELETE on the head of each list, which C++ cannot name.
if(TARGET differential_fortran)
    target_sources(differential_fortran PRIVATE delete_probe.f90)
endif()
