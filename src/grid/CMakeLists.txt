# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The computational grid and the input grids on it, from swanpre1, swanmain,
# swanparll and swanser: building the grid and its boundary, checking input
# grids, and interpolating inputs onto the grid.
add_library(barracuda_grid STATIC
    cgboun.cpp
    cginit.cpp
    cvmesh.cpp
    inmesh.cpp
    newt1d.cpp
    newton.cpp
    numstr.cpp
    pvalid.cpp
    separarea.cpp
    sinbtg.cpp
    sincmp.cpp
    sinupt.cpp
    sprcon.cpp
    ssfill.cpp
    sshape.cpp
    svalqi.cpp
    swancreateedges.cpp
    swanfindpoint.cpp
    swangridtopology.cpp
    swaninitcompgrid.cpp
    swaninterpolatepoint.cpp
    swancrossobstacle.cpp
    swanprepcomp.cpp
    swanreadgrid.cpp
    swdecomp.cpp
    swdim.cpp
    swobst.cpp
    swprep.cpp
    tcross.cpp
    txpbla.cpp
    validbp.cpp)
target_link_libraries(barracuda_grid PUBLIC barracuda_kinematics barracuda_service barracuda_command
                                            barracuda_model barracuda_fortran)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp)
# compile for the device too, with code the device links across files.
if(BARRACUDA_CUDA)
    set_source_files_properties(svalqi.cpp swancrossobstacle.cpp tcross.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_grid PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
