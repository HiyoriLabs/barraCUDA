# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Source terms: wind input, whitecapping, bottom friction, depth-induced
# breaking and nonlinear interactions.
add_library(barracuda_physics STATIC
    brkpar.cpp
    fac3ww.cpp
    fac4ww.cpp
    frabre.cpp
    perexc.cpp
    range4.cpp
    sbot.cpp
    sintgrl.cpp
    ssurf.cpp
    surf_rough_ecmwf.cpp
    surf_rough_fan.cpp
    swanintgratspc.cpp
    swbidw.cpp
    swcap.cpp
    swdcta.cpp
    swind5.cpp
    swsnl2.cpp
    tcoef.cpp
    windp1.cpp
    windp2.cpp
    windp3.cpp
    wndpar.cpp)
target_link_libraries(barracuda_physics PUBLIC
    barracuda_grid barracuda_kinematics barracuda_service barracuda_command barracuda_mathlib)

# The other source terms: wind input, whitecapping, swell dissipation,
# quadruplets, triads, sea ice, mud, turbulence, vegetation and Bragg
# scattering.
target_sources(barracuda_physics PRIVATE
    calc_lfactor.cpp
    calc_sds.cpp
    filbrg.cpp
    filnl3.cpp
    filsin.cpp
    sice.cpp
    smud.cpp
    sswell_ardhuin.cpp
    sswell_rogers.cpp
    sswell_zieger.cpp
    sturbv.cpp
    sveg.cpp
    swbragg1.cpp
    swbragg2.cpp
    swbragg3.cpp
    swbrbot.cpp
    swcap8.cpp
    swdncta.cpp
    swfb.cpp
    swfbxy.cpp
    swftim.cpp
    swind0.cpp
    swind0_nrl.cpp
    swind3.cpp
    swind4.cpp
    swind_dbyb.cpp
    swlta.cpp
    swsnl1.cpp
    swsnl3.cpp
    swsnl4.cpp
    swsnl8.cpp)

# The exact quadruplets of G. van Vledder (XNL) and their interface with
# SOURCE, and, for the CUDA backend, the tables of their grids and their
# computation at a point as a device makes it.
target_sources(barracuda_physics PRIVATE
    m_fileio.cpp
    serv_xnl4v5.cpp
    swintfxnl.cpp
    xnl_admin.cpp
    xnl_device.cpp
    xnl_functions.cpp
    xnl_grid.cpp
    xnl_locus.cpp
    xnl_main.cpp
    xnl_tables.cpp)

# Infragravity waves: the biphase of the triads and the infragravity energy
# of SwanIEM.
target_sources(barracuda_physics PRIVATE
    swanieminitig.cpp
    swaniemmeanwav.cpp
    swaniemncalc.cpp
    swaniemsrfbeat.cpp
    swbipm.cpp)

# The quasi-coherent model of SwanQCM: QC scattering and QC surf breaking.
target_sources(barracuda_physics PRIVATE
    filqcm.cpp
    qcsource.cpp
    swangradwig.cpp
    swqcdft.cpp
    swqcinit.cpp
    swqcscat.cpp
    swqcsurf.cpp
    swqcuft.cpp
    swqcwig.cpp
    tukeywin.cpp)

# The routines of the sweep that the CUDA backend runs (model/sweep.hpp)
# compile for the device too, with code the device links across files.
if(BARRACUDA_CUDA)
    set_source_files_properties(
        brkpar.cpp
        calc_lfactor.cpp
        calc_sds.cpp
        filbrg.cpp
        filnl3.cpp
        filqcm.cpp
        filsin.cpp
        frabre.cpp
        perexc.cpp
        qcsource.cpp
        range4.cpp
        sbot.cpp
        serv_xnl4v5.cpp
        sice.cpp
        sintgrl.cpp
        smud.cpp
        ssurf.cpp
        sswell_ardhuin.cpp
        sswell_rogers.cpp
        sswell_zieger.cpp
        sturbv.cpp
        surf_rough_ecmwf.cpp
        surf_rough_fan.cpp
        sveg.cpp
        swanintgratspc.cpp
        swbidw.cpp
        swbragg1.cpp
        swbragg2.cpp
        swbragg3.cpp
        swcap.cpp
        swcap8.cpp
        swdcta.cpp
        swdncta.cpp
        swfb.cpp
        swftim.cpp
        swind0.cpp
        swind0_nrl.cpp
        swind3.cpp
        swind4.cpp
        swind5.cpp
        swind_dbyb.cpp
        swlta.cpp
        swqcdft.cpp
        swqcscat.cpp
        swqcuft.cpp
        swqcwig.cpp
        swsnl1.cpp
        swsnl2.cpp
        swsnl3.cpp
        swsnl4.cpp
        swsnl8.cpp
        tukeywin.cpp
        windp1.cpp
        windp2.cpp
        windp3.cpp
        wndpar.cpp
        xnl_device.cpp
        PROPERTIES LANGUAGE CUDA)
    set_target_properties(barracuda_physics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
