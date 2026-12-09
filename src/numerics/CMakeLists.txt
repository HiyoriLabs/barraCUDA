# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Propagation numerics: velocities, upwind schemes and the matrix coefficients
# of the propagation terms, and the wave-induced setup.
add_library(barracuda_numerics STATIC
    action.cpp
    adddis.cpp
    difpar.cpp
    dspher.cpp
    reflect.cpp
    sandl.cpp
    setup2d.cpp
    setupp.cpp
    sordup.cpp
    spredt.cpp
    sprosd.cpp
    sproxy.cpp
    strsd.cpp
    strssb.cpp
    strssi.cpp
    strsxy.cpp
    swandiffpar.cpp
    swandispparm.cpp
    swangraddepthork.cpp
    swangradvel.cpp
    swangsecorr.cpp
    swanpropvels.cpp
    swanpropvelx.cpp
    swansweepsel.cpp
    swantranspac.cpp
    swantranspx.cpp
    swapar.cpp
    swflxd.cpp
    swgeom.cpp
    swpsel.cpp
    swtrcf.cpp)
target_link_libraries(barracuda_numerics PUBLIC
    barracuda_grid barracuda_kinematics barracuda_physics barracuda_service barracuda_command barracuda_mathlib)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp)
# compile for the device too, with code the device links across files.
if(BARRACUDA_CUDA)
    set_source_files_properties(
        action.cpp
        dspher.cpp
        reflect.cpp
        sandl.cpp
        sordup.cpp
        spredt.cpp
        sprosd.cpp
        sproxy.cpp
        strsd.cpp
        strssb.cpp
        strssi.cpp
        strsxy.cpp
        swandispparm.cpp
        swangraddepthork.cpp
        swangradvel.cpp
        swangsecorr.cpp
        swanpropvels.cpp
        swanpropvelx.cpp
        swansweepsel.cpp
        swantranspac.cpp
        swantranspx.cpp
        swapar.cpp
        swflxd.cpp
        swgeom.cpp
        swpsel.cpp
        swtrcf.cpp
        PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_numerics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    # Only the diagnostic device image runs these routines on the device
    # (backend/cuda/cuda_backend.hpp): their host code compiles as before.
    set_source_files_properties(adddis.cpp PROPERTIES BARRACUDA_DIAGNOSTIC_DEVICE ON)
endif()
