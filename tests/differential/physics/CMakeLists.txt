# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of the source terms.
target_sources(differential_objects PRIVATE
    brkpar_test.cpp
    fac3ww_test.cpp
    fac4ww_test.cpp
    frabre_test.cpp
    perexc_test.cpp
    range4_test.cpp
    sbot_test.cpp
    sintgrl_test.cpp
    ssurf_test.cpp
    surf_rough_ecmwf_test.cpp
    surf_rough_fan_test.cpp
    swanintgratspc_test.cpp
    swbidw_test.cpp
    swcap_test.cpp
    swdcta_test.cpp
    swind5_test.cpp
    swsnl2_test.cpp
    tcoef_test.cpp
    windp1_test.cpp
    windp2_test.cpp
    windp3_test.cpp
    wndpar_test.cpp)
target_link_libraries(differential_objects PRIVATE barracuda_physics)

# Tests of the other source terms.
target_sources(differential_objects PRIVATE
    bragg_test.cpp
    calc_lfactor_test.cpp
    calc_sds_test.cpp
    filsin_test.cpp
    quadruplets_test.cpp
    sinks_test.cpp
    sswell_test.cpp
    swbrbot_test.cpp
    swcap8_test.cpp
    swfbxy_test.cpp
    swind0_nrl_test.cpp
    swind0_test.cpp
    swind3_test.cpp
    swind4_test.cpp
    swind_dbyb_test.cpp
    triads_test.cpp)

# Explicit-shape wrappers for the module procedures with assumed-shape
# arrays.
if(TARGET differential_fortran)
    target_sources(differential_fortran PRIVATE sdsbabanin_wrappers.f90)
endif()

# Tests of the infragravity waves.
target_sources(differential_objects PRIVATE
    swanieminitig_test.cpp
    swaniemmeanwav_test.cpp
    swaniemncalc_test.cpp
    swaniemsrfbeat_test.cpp
    swbipm_test.cpp)

# Tests of the exact quadruplets.
target_sources(differential_objects PRIVATE
    m_fileio_test.cpp
    serv_xnl4v5_test.cpp
    swintfxnl_test.cpp
    xnl_admin_test.cpp
    xnl_config_test.cpp
    xnl_device_test.cpp
    xnl_functions_test.cpp
    xnl_grid_test.cpp
    xnl_locus_test.cpp
    xnl_main_test.cpp
    xnl_tables_test.cpp)

# Tests of the quasi-coherent model.
target_sources(differential_objects PRIVATE
    filqcm_test.cpp
    qcsource_test.cpp
    swqcdft_test.cpp
    swqcinit_test.cpp
    swqcscat_test.cpp
    swqcsurf_test.cpp
    swqcwig_test.cpp)
