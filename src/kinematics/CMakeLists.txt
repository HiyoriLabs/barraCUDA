# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Dispersion relation and propagation velocities.
add_library(barracuda_kinematics STATIC kscip1.cpp kscip2.cpp ng.cpp)
target_link_libraries(barracuda_kinematics PUBLIC barracuda_command barracuda_mathlib)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp)
# compile for the device too, with code the device links across files.
if(BARRACUDA_CUDA)
    set_source_files_properties(
        kscip1.cpp
        kscip2.cpp
        ng.cpp
        PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_kinematics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
