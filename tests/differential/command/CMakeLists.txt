# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the command-reader and message routines from ocp*.ftn, and of the
# command interpreter.

target_sources(differential_objects PRIVATE
    backup_test.cpp
    bugfix_test.cpp
    copych_test.cpp
    dtinti_test.cpp
    dtreti_test.cpp
    dtstti_test.cpp
    dttime_test.cpp
    dttist_test.cpp
    dttiwr_test.cpp
    eqcstr_test.cpp
    eqdble_test.cpp
    eqreal_test.cpp
    for_test.cpp
    getkar_test.cpp
    ignore_test.cpp
    incstr_test.cpp
    inctim_test.cpp
    indble_test.cpp
    inintg_test.cpp
    inintv_test.cpp
    initvd_test.cpp
    inkeyw_test.cpp
    inreal_test.cpp
    keywis_test.cpp
    leesel_test.cpp
    lsplit_test.cpp
    mkpath_test.cpp
    nwline_test.cpp
    ocdtim_test.cpp
    ocpini_test.cpp
    ocpmix_test.cpp
    putkar_test.cpp
    rdinit_test.cpp
    reference_clock.cpp
    reparm_test.cpp
    retstp_test.cpp
    scenario.cpp
    session.cpp
    sprout_test.cpp
    stpnow_test.cpp
    svartp_test.cpp
    swinit_test.cpp
    swnmps_test.cpp
    swread_test.cpp
    swreoq_test.cpp
    swreps_test.cpp
    swsync_test.cpp
    tabhed_test.cpp
    upcase_test.cpp
    wrnkey_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_command barracuda_startup)
if(TARGET differential_fortran)
    target_sources(differential_fortran PRIVATE swread_scrub.f90)
endif()
