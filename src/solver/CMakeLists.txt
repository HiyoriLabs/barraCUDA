# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The iteration machinery from swancom1: the computation of a time step and
# at a grid point, the action-density solver, limiters, rescaling, convergence
# checks, the source terms at a grid point and the print of the run's settings.
add_library(barracuda_solver STATIC
    hjlim.cpp
    host_iteration.cpp
    init_constants.cpp
    insac.cpp
    iteration.cpp
    philim.cpp
    rescale.cpp
    saccur.cpp
    solmat.cpp
    solmt1.cpp
    solpre.cpp
    source.cpp
    swacc.cpp
    swancompunstruc.cpp
    swanconvaccur.cpp
    swanconvstopc.cpp
    swanvertex.cpp
    swanvertlist.cpp
    swcomp.cpp
    swmtlb.cpp
    swompu.cpp
    swprset.cpp
    swsip.cpp
    swstpc.cpp
    vertex_iteration.cpp
    vertex_levels.cpp)
target_link_libraries(barracuda_solver PUBLIC
    barracuda_numerics barracuda_physics barracuda_output barracuda_service barracuda_command
    barracuda_mathlib)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp),
# SWCOMP's work at the points between the sweeps, and SwanCompUnstruc's at
# the vertices, compile for the device too, with code the device links across
# files.
if(BARRACUDA_CUDA)
    set_source_files_properties(
        hjlim.cpp
        iteration.cpp
        philim.cpp
        rescale.cpp
        saccur.cpp
        solmat.cpp
        solmt1.cpp
        solpre.cpp
        source.cpp
        swanvertex.cpp
        swompu.cpp
        swsip.cpp
        swstpc.cpp
        vertex_iteration.cpp
        PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_solver PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
