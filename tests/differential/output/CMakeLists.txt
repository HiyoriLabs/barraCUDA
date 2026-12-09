# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the output routines.
target_sources(differential_objects PRIVATE
    ac2tst_test.cpp
    angdeg_test.cpp
    evalf_test.cpp
    pltsrc_test.cpp
    sblkpt_test.cpp
    srawpt_test.cpp
    swancomputeforce_test.cpp
    swaninterpolateac_test.cpp
    swaninterpolateoutput_test.cpp
    swanvtkpdatasets_test.cpp
    swanvtkwritedata_test.cpp
    swanvtkwriteheader_test.cpp
    swblkp_test.cpp
    swblkv_test.cpp
    swblok_test.cpp
    swcmsp_test.cpp
    swipol_test.cpp
    swoddc_test.cpp
    swoexa_test.cpp
    swoexc_test.cpp
    swoexd_test.cpp
    swoexf_test.cpp
    swoina_test.cpp
    swordc_test.cpp
    swoutp_test.cpp
    swpart_test.cpp
    swrmat_test.cpp
    swspec_test.cpp
    swtabp_test.cpp
    wrspec_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_output)
