# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# SWAN's command reader and the utilities every routine uses (ocp*.ftn), and
# the command interpreter: SWREAD and the routines that read its commands.
add_library(barracuda_command STATIC
    backup.cpp
    bugfix.cpp
    copych.cpp
    dtinti.cpp
    dtreti.cpp
    dtstti.cpp
    dttime.cpp
    dttist.cpp
    dttiwr.cpp
    eqcstr.cpp
    eqdble.cpp
    for.cpp
    getkar.cpp
    ignore.cpp
    incstr.cpp
    inctim.cpp
    indble.cpp
    inintg.cpp
    inintv.cpp
    initvd.cpp
    inkeyw.cpp
    inreal.cpp
    keywis.cpp
    leesel.cpp
    lsplit.cpp
    mkpath.cpp
    nwline.cpp
    ocdtim.cpp
    ocpmix.cpp
    putkar.cpp
    rdinit.cpp
    reparm.cpp
    retstp.cpp
    siray.cpp
    sprout.cpp
    svartp.cpp
    swnmps.cpp
    swread.cpp
    swreoq.cpp
    swreps.cpp
    swsync.cpp
    upcase.cpp
    wrnkey.cpp)
# The command interpreter calls routines of the other areas, which call the
# command reader in turn; CMake repeats the static libraries of such a cycle
# on the link line.
target_link_libraries(barracuda_command PUBLIC barracuda_boundary barracuda_grid barracuda_input
                                               barracuda_output barracuda_service barracuda_mathlib
                                               barracuda_model barracuda_fortran)

# OCPINI and SWINIT, which start a run, call TXPBLA from the grid routines,
# which themselves need the command reader.
add_library(barracuda_startup STATIC
    ocpini.cpp
    swinit.cpp)
target_link_libraries(barracuda_startup PUBLIC barracuda_command barracuda_grid)
