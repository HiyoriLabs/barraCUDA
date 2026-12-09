# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The boundary and initial conditions, from swanpre1, swanpre2, swanmain and
# SwanBndStruc: the boundary commands and files, nesting, the input fields and
# boundary spectra that a computation updates as it runs, and the initial wave
# field.
add_library(barracuda_boundary STATIC
    bcfile.cpp
    bcwamn.cpp
    bcww3n.cpp
    bounpt.cpp
    initva.cpp
    rbfile.cpp
    respec.cpp
    snexti.cpp
    swanbndstruc.cpp
    swanbpntlist.cpp
    swbcpt.cpp
    swboun.cpp
    swinco.cpp
    swrbc.cpp)
target_link_libraries(barracuda_boundary PUBLIC barracuda_input barracuda_grid barracuda_service
                                                barracuda_command barracuda_model
                                                barracuda_fortran barracuda_mathlib)
