# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the computational and input grids.
target_sources(differential_objects PRIVATE
    cgboun_test.cpp
    cginit_test.cpp
    cvmesh_test.cpp
    inmesh_test.cpp
    newt1d_test.cpp
    newton_test.cpp
    numstr_test.cpp
    pvalid_test.cpp
    separarea_test.cpp
    sinupt_test.cpp
    sprcon_test.cpp
    ssfill_test.cpp
    sshape_test.cpp
    svalqi_test.cpp
    swanfindpoint_test.cpp
    swangridtopology_test.cpp
    swaninterpolatepoint_test.cpp
    swanprepcomp_test.cpp
    swanreadgrid_test.cpp
    swdecomp_test.cpp
    swdim_test.cpp
    swobst_test.cpp
    swprep_test.cpp
    tcross_test.cpp
    txpbla_test.cpp
    validbp_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_grid)
