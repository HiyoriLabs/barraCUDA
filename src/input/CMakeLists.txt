# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The input fields, from ocpmix, swanpre1 and swanmain: the input grids, the
# reading of 2-D arrays such as bottoms and wind fields, and the updating of
# nonstationary input fields as a computation runs.
add_library(barracuda_input STATIC
    flfile.cpp
    inar2d.cpp
    sinpgr.cpp
    sredep.cpp)
target_link_libraries(barracuda_input PUBLIC barracuda_grid barracuda_service barracuda_command
                                             barracuda_model barracuda_fortran barracuda_mathlib)
