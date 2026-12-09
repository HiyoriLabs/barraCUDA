// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn, SUBROUTINE SWINITMPI, serial text: the lines
// marked !MPI are left out.

#include "program/swinitmpi.hpp"

namespace barracuda::swan {

void swinitmpi(model::Modules& m) {
    model::Ocpcomm4& o4 = m.ocpcomm4;
    model::MParall& par = m.m_parall;
    o4.leverr = 0;
    o4.maxerr = 1;
    o4.itrace = 0;

    // --- initialize common variables
    par.inode = 0;
    par.nproc = 1;

    par.inode = par.inode + 1;

    // --- determine whether this is a parallel run or not
    if (par.nproc > 1) {
        par.parll = true;
    } else {
        par.parll = false;
    }

    // --- am I master?
    par.iammaster = par.inode == model::MParall::master;
}

}  // namespace barracuda::swan
