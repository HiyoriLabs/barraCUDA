# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Output from swanout1, swanout2 and swanser: output locations, interpolation
# onto them, the output quantities, and the tables, spectra and blocks written.
add_library(barracuda_output STATIC
    ac2tst.cpp
    angdeg.cpp
    evalf.cpp
    pltsrc.cpp
    sblkpt.cpp
    srawpt.cpp
    swancomputeforce.cpp
    swaninterpolateac.cpp
    swaninterpolateoutput.cpp
    swanvtkpdatasets.cpp
    swanvtkwritedata.cpp
    swanvtkwriteheader.cpp
    swblkp.cpp
    swblkv.cpp
    swblok.cpp
    swcmsp.cpp
    swipol.cpp
    swoddc.cpp
    swoexa.cpp
    swoexc.cpp
    swoexd.cpp
    swoexf.cpp
    swoina.cpp
    swordc.cpp
    swoutp.cpp
    swpart.cpp
    swrmat.cpp
    swspec.cpp
    swtabp.cpp
    wrspec.cpp)
target_link_libraries(barracuda_output PUBLIC barracuda_grid barracuda_kinematics
    barracuda_physics barracuda_service barracuda_command barracuda_mathlib)
