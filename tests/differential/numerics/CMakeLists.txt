# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the propagation numerics.
target_sources(differential_objects PRIVATE
    action_test.cpp
    adddis_test.cpp
    difpar_test.cpp
    dspher_test.cpp
    reflect_test.cpp
    sandl_test.cpp
    setup2d_test.cpp
    setupp_test.cpp
    sordup_test.cpp
    spredt_test.cpp
    sprosd_test.cpp
    sproxy_test.cpp
    strsd_test.cpp
    strssb_test.cpp
    strssi_test.cpp
    strsxy_test.cpp
    swandiffpar_test.cpp
    swandispparm_test.cpp
    swangraddepthork_test.cpp
    swangradvel_test.cpp
    swangsecorr_test.cpp
    swanpropvels_test.cpp
    swanpropvelx_test.cpp
    swansweepsel_test.cpp
    swantranspac_test.cpp
    swantranspx_test.cpp
    swapar_test.cpp
    swflxd_test.cpp
    swgeom_test.cpp
    swpsel_test.cpp
    swtrcf_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_numerics)
