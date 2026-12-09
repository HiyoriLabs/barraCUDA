# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the service routines.
target_sources(differential_objects PRIVATE
    chgbas_test.cpp
    cvchek_test.cpp
    degcnv_test.cpp
    gammaf_test.cpp
    gammln_test.cpp
    hsobnd_test.cpp
    intstr_test.cpp
    readxy_test.cpp
    refixy_test.cpp
    sintrp_test.cpp
    swbroadc_test.cpp
    swcollect_test.cpp
    swcopi_test.cpp
    swcopr_test.cpp
    swexchg_test.cpp
    swgather_test.cpp
    swrecvnb_test.cpp
    swreduce_test.cpp
    swreduci_test.cpp
    swreducr_test.cpp
    swsendnb_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_service)

# Tests of the complex FFTs of FFTPACK 5.1.
target_sources(differential_objects PRIVATE
    cfft2_test.cpp
    cfftm_test.cpp
    cmfk_test.cpp
    r8_mcfti1_test.cpp
    xerfft_test.cpp)
