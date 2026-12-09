# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# SWAN's program shell, from swanprog, swanmain, swanparll and swmod2: the
# main program, the run of one input file, the checks of its settings and the
# clean-up after it.
add_library(barracuda_program STATIC
    delete.cpp
    errchk.cpp
    program.cpp
    swclme.cpp
    swexitmpi.cpp
    swinitmpi.cpp
    swmain.cpp)
target_link_libraries(barracuda_program PUBLIC barracuda_solver barracuda_output barracuda_boundary
                                               barracuda_startup barracuda_grid barracuda_physics
                                               barracuda_service barracuda_command barracuda_model
                                               barracuda_fortran barracuda_mathlib)
