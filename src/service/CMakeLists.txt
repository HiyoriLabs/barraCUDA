# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Service routines: coordinate conversions, interpolation, copies,
# reductions, and the complex FFTs of FFTPACK 5.1.
add_library(barracuda_service STATIC
    cfft2.cpp
    cfftm.cpp
    chgbas.cpp
    cmf2k.cpp
    cmf3k.cpp
    cmf4k.cpp
    cmf5k.cpp
    cmfgk.cpp
    cmfm1.cpp
    cvchek.cpp
    degcnv.cpp
    gammaf.cpp
    gammln.cpp
    hsobnd.cpp
    intstr.cpp
    r8_mcfti1.cpp
    readxy.cpp
    refixy.cpp
    sintrp.cpp
    swbroadc.cpp
    swcollect.cpp
    swcopi.cpp
    swcopr.cpp
    swexchg.cpp
    swgather.cpp
    swreduce.cpp
    xerfft.cpp)
target_link_libraries(barracuda_service PUBLIC barracuda_command barracuda_mathlib)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp)
# compile for the device too, with code the device links across files. Of
# FFTPACK's transforms, which the quasi-coherent model calls at the points of
# a sweep, those are CFFT2B and CFFT2F, and the transforms, passes and checks
# they call; CFFT2I and CFFTMI, which set the transforms up, run on the host
# only.
if(BARRACUDA_CUDA)
    set_source_files_properties(
        cfft2.cpp
        cfftm.cpp
        cmf2k.cpp
        cmf3k.cpp
        cmf4k.cpp
        cmf5k.cpp
        cmfgk.cpp
        cmfm1.cpp
        degcnv.cpp
        gammaf.cpp
        gammln.cpp
        PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_service PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
